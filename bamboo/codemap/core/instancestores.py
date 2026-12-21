"""Instances a corpus store may set by a computed name: the census the logger walk's attribute step stops on
(design_attrstop d1 / d2, the auditor's R1369 B, R1371, R1374).

The walk binds ``<self>.<attr>`` to the ``<self>.<attr> = v`` stores of the family's methods
(panda.loggerbuild.WrapsWalk._attribute).  A store by a computed name sets an attribute no such statement spells, so
where one may reach the step's object the step stops (fail-closed, whatever the store holds).  The census, over the
corpus trees, once per build:

- the stores: :func:`~bamboo.codemap.core.declared.stored_by_name`'s forms with a name that is not a constant string
  -- ``setattr`` / ``delattr``, ``__setattr__`` / ``__delattr__`` bound or through a class (``object.__setattr__``,
  ``super().__setattr__``), a forwarder's call (SpecBase's ``_orig_setattr``) -- and a store into ``x.__dict__`` or
  ``vars(x)`` by a computed key or through a changing method (``update``, ``setdefault``, ``pop``, ...);
- a class defining ``__setattr__`` or ``__delattr__``: its plain stores run its own code; one defining
  ``__getattribute__`` or ``__getattr__``: a read runs its own code, so it need not give what a store put there
  (R1379 (ii));
- each store's receiver:
  - ``<self>`` -- a method's first parameter (not a staticmethod's), never rebound, read in the method or a scope
    inside it that does not bind the name -- a local every binding of which is ``= <self>`` (an alias), or
    ``super()``: the method's class;
  - otherwise *receivers*, the build's reading of the receiver's type: each corpus class it names (an instance, or the
    class object: ``type[C]``) is marked, and for an outside class every corpus class whose order holds it, since
    the object may be any of them (R1397 1: ``x: logging.Handler`` marks the corpus's Handler subclasses); an outside
    class no corpus class is below marks nothing (``argparse.Namespace``, a module);
  - no type read (``object``, ``Any``, ``type``, a protocol: *receivers* gives None) marks names, not classes -- the
    keys or the items of a constant display the name is drawn from by a ``for`` (``for k, v in D.items()``), where
    the declared-constants census shows the display constant, or a dict display's keys unchanged where its values
    are not literals (*constant*); any other name marks every name.

:meth:`InstanceStores.stops`: a step stops where its family (the classes its object may be, loggerbuild's related)
holds a marked class or a class whose order is not read, or where its attribute is a marked name.

Named limits -- what the census does not see (the walk's attribute step names no premise yet: the unnamed hole,
carried with its counts and the triggers for naming it, R1374 1 / R1375): the files the corpus walks past (read by
no census here; on the pins today a plugin factory's ``setattr(inst, key, value)`` per configured key, and two
modules' ``__dict__`` loads), code outside the pin, ``exec`` / ``eval`` text, ``__dict__`` taken as a value (an
alias of it), a store by name reached through ``getattr`` or a name not spelled, and a constant-name store on another
receiver (``plugin.logger = x``).  Nor does loggerbuild.WrapsWalk._stores read, beside the plain ``<self>.<attr> = v``,
a store on <self> by a literal name (``setattr`` / ``object.__setattr__`` / ``super().__setattr__`` /
``<self>.__dict__[...]`` / ``vars(<self>)[...]``), into a tuple or list target, as a ``for`` / ``with`` /
comprehension target, an augmented store, or one through an alias of <self> (``me = self; me.logger = x``): a step
binds to the plain stores and misses those.  None of them stores to the seven tied attributes on s / j (R1397 2:
unseen_self_stores.py over every file of both pins, walked-past files and tests included, 0).
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from bamboo.codemap.core.declared import bound_in, forwarders, stored_by_name
from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.keys import DefKey, Module, OutsideType

#: The receiver's classes as the build reads its type: corpus classes and outside classes (the census marks the corpus
#: classes below an outside one); None where no type is read -- the names rule's case.
Receivers = Callable[[Module, ast.expr], Optional[Sequence[Union[DefKey, OutsideType]]]]
#: A constant display's value the names rule reads: the declared-constants census's Known value for the display the
#: expression names, else None.
Constant = Callable[[Module, ast.expr], Optional[object]]

#: A class's own methods that make its plain attribute stores run its code.
STORE_DUNDERS = ("__setattr__", "__delattr__")
#: A class's own methods that make an attribute read run its code: the read need not give what a store put there
#: (R1379 (ii): a step reads its stores only where no class of its family overrides attribute reads).
READ_DUNDERS = ("__getattribute__", "__getattr__")
#: The methods of a ``__dict__`` that change it.
_DICT_CHANGES = frozenset({"update", "setdefault", "pop", "popitem", "clear", "__setitem__", "__delitem__"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)  # fmt: skip


@dataclass
class InstanceStores:
    """What :func:`census` read: the marked classes and names, each with its sites (``path:line form``); the sites
    that mark every name; the classes whose order is not read; the counts by form and by how the receiver was read."""

    classes: dict[DefKey, list[str]] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)
    every_name: list[str] = field(default_factory=list)
    unordered: frozenset[DefKey] = frozenset()
    counts: Counter[str] = field(default_factory=Counter)

    def stops(self, family: Iterable[DefKey], attr: str) -> bool:
        """Whether an attribute step reading *attr* of an object of one of *family* stops."""
        if self.every_name or attr in self.names:
            return True
        return any(one in self.classes or one in self.unordered for one in family)


#: No census: no step stops on it.
NONE = InstanceStores()


@dataclass(frozen=True)
class _Scope:
    """Where a node sits: the class a method's ``<self>`` holds an object of, the name ``<self>`` goes by there (None
    where no name does), its aliases, and the scopes from the innermost out (the names rule's lookup)."""

    cls: Optional[DefKey] = None
    me: Optional[str] = None
    aliases: frozenset[str] = frozenset()
    scopes: tuple[ast.AST, ...] = ()


def census(
    trees: Iterable[tuple[Module, ast.Module]],
    key_of: Callable[[ast.ClassDef], Optional[DefKey]],
    classes: Iterable[DefKey],
    mro: Callable[[DefKey], object],
    receivers: Receivers,
    constant: Constant,
) -> InstanceStores:
    """The census over *trees* (the corpus).  *key_of*: a class's key; *classes*: the corpus classes, whose orders
    *mro* reads (a class it gives no tuple for is unordered); *receivers*, *constant*: the module docstring's."""
    trees, classes = list(trees), list(classes)
    found = InstanceStores(unordered=frozenset(one for one in classes if not isinstance(mro(one), tuple)))
    # the corpus classes below each outside class: a receiver typed to it may be any of them (R1397 1)
    below: dict[OutsideType, list[DefKey]] = {}
    for one in classes:
        order = mro(one)
        for base in order if isinstance(order, tuple) else ():
            if isinstance(base, OutsideType):
                below.setdefault(base, []).append(one)
    forwards = forwarders(tree for _module, tree in trees)
    for module, tree in trees:
        _Census(found, module, key_of, receivers, constant, forwards, below).visit(tree, _Scope(scopes=(tree,)))
    return found


class _Census:
    def __init__(self, found: InstanceStores, module: Module, key_of: Callable[[ast.ClassDef], Optional[DefKey]],
                 receivers: Receivers, constant: Constant, forwards: dict,
                 below: dict[OutsideType, list[DefKey]]) -> None:  # fmt: skip
        self.found, self.module, self.key_of = found, module, key_of
        self.receivers, self.constant, self.forwards, self.below = receivers, constant, forwards, below

    def visit(self, node: ast.AST, scope: _Scope) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                self._class(child, scope)
            elif isinstance(child, _SCOPES):
                self._read(child, scope)
                self.visit(child, self._inner(child, scope))
            else:
                self._read(child, scope)
                self.visit(child, scope)

    def _class(self, node: ast.ClassDef, scope: _Scope) -> None:
        for one in (*node.bases, *node.keywords, *node.decorator_list):
            self._read(one, scope)  # read in the scope around the class
            self.visit(one, scope)
        key = self.key_of(node)
        for one in node.body:
            if isinstance(one, _FUNCTIONS) and one.name in (*STORE_DUNDERS, *READ_DUNDERS):
                self.found.counts[f"defined {one.name}"] += 1
                self._mark_class(key, one.lineno, f"defined {one.name}")
        # the class body's own names; a function inside it does not see them (its scopes skip the class)
        inside = _Scope(scopes=(node, *scope.scopes))
        for one in node.body:
            if isinstance(one, _FUNCTIONS):
                self.visit(one, self._method(one, key, scope.scopes))
            elif isinstance(one, ast.ClassDef):
                self._class(one, inside)
            else:
                self._read(one, inside)
                self.visit(one, inside)

    def _method(self, node: ast.FunctionDef | ast.AsyncFunctionDef, cls: Optional[DefKey],
                outer: tuple[ast.AST, ...]) -> _Scope:  # fmt: skip
        """The scope of a method's body: ``<self>`` its first parameter unless a staticmethod's or rebound."""
        positional = [one.arg for one in (*node.args.posonlyargs, *node.args.args)]
        static = any(isinstance(one, ast.Name) and one.id == "staticmethod" for one in node.decorator_list)
        me = positional[0] if positional and not static and cls is not None else None
        if me is not None and (len(bound_in(node).get(me, ())) != 1 or _nonlocal(node, me)):
            me = None
        return _Scope(cls, me, _aliases(node, me), (node, *outer))

    def _inner(self, node: ast.AST, scope: _Scope) -> _Scope:
        """A scope inside a method keeps ``<self>`` where it binds neither the name nor an alias's."""
        bound = bound_in(node)
        me = scope.me if scope.me is not None and scope.me not in bound else None
        kept = frozenset(one for one in scope.aliases if one not in bound)
        return _Scope(scope.cls if me is not None or kept else None, me, kept | _aliases(node, me),
                      (node, *scope.scopes))  # fmt: skip

    # --- one node ---

    def _read(self, node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, ast.Call):
            placed = stored_by_name(node, self.forwards)
            if placed is not None and not _constant_name(placed.name):
                self._store(placed.receiver, placed.name, node.lineno, placed.kind, scope)
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _DICT_CHANGES:
                held = _dict_of(node.func.value)
                if held is not None:
                    self._store(held, None, node.lineno, "__dict__", scope)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = list(node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target])
            while targets:
                target = targets.pop()
                if isinstance(target, (ast.Tuple, ast.List)):
                    targets.extend(target.elts)
                elif isinstance(target, ast.Starred):
                    targets.append(target.value)
                elif isinstance(target, ast.Subscript):
                    held = _dict_of(target.value)
                    if held is not None and not _constant_name(target.slice):
                        self._store(held, target.slice, node.lineno, "__dict__", scope)

    def _store(self, receiver: Optional[ast.expr], name: Optional[ast.expr], line: int, form: str,
               scope: _Scope) -> None:  # fmt: skip
        site = f"{self.module.path}:{line} {form}"
        self.found.counts[form] += 1
        if receiver is not None and scope.cls is not None and _is_self(receiver, scope):
            self.found.counts["receiver <self>"] += 1
            self._mark_class(scope.cls, line, form)
            return
        typed = self.receivers(self.module, receiver) if receiver is not None else None
        if typed is not None:
            self.found.counts["receiver typed"] += 1
            for one in typed:
                if isinstance(one, OutsideType):  # an outside class: any corpus class below it may be the object
                    self.found.counts["receiver outside-typed"] += 1
                    for cls in self.below.get(one, ()):
                        self.found.classes.setdefault(cls, []).append(f"{site} below {one.fqname}")
                else:
                    self.found.classes.setdefault(one, []).append(site)
            return
        self.found.counts["receiver untyped"] += 1
        names = self._names(name, scope) if name is not None else None
        if names is None:
            self.found.every_name.append(site)
            return
        for each in names:
            self.found.names.setdefault(each, []).append(site)

    def _mark_class(self, cls: Optional[DefKey], line: int, form: str) -> None:
        site = f"{self.module.path}:{line} {form}"
        if cls is None:
            self.found.every_name.append(site)  # a class the index does not key: nothing to mark, so everything
            return
        self.found.classes.setdefault(cls, []).append(site)

    def _names(self, name: ast.expr, scope: _Scope) -> Optional[list[str]]:
        """The names a computed name may be: a ``for`` target over a constant display's keys or items, the target
        bound by that loop only, in the innermost scope binding it; None for any other."""
        if not isinstance(name, ast.Name):
            return None
        holder = next((one for one in scope.scopes if name.id in bound_in(one)), None)
        if holder is None:
            return None
        bindings = bound_in(holder).get(name.id, [])
        if len(bindings) != 1:
            return None
        loop = _loop_of(holder, bindings[0])
        if loop is None:
            return None
        target, source = loop
        items = isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) and source.func.attr == "items"
        keys = isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) and source.func.attr == "keys"
        if isinstance(source, ast.Call) and (source.args or source.keywords or not (items or keys)):
            return None
        display = source
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute):
            display = source.func.value
        if items:
            if not (isinstance(target, ast.Tuple) and target.elts and target.elts[0] is bindings[0]):
                return None
        elif target is not bindings[0]:
            return None
        value = self.constant(self.module, display)
        return _spelled(value, keys or items)


def _constant_name(name: Optional[ast.expr]) -> bool:
    return isinstance(name, ast.Constant) and isinstance(name.value, str)


def _dict_of(node: ast.expr) -> Optional[ast.expr]:
    """The object whose ``__dict__`` *node* is: ``x.__dict__`` or ``vars(x)``."""
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return node.value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars"
            and len(node.args) == 1 and not node.keywords):  # fmt: skip
        return node.args[0]
    return None


def _is_self(receiver: ast.expr, scope: _Scope) -> bool:
    if isinstance(receiver, ast.Name):
        return receiver.id == scope.me or receiver.id in scope.aliases
    return (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) and receiver.func.id == "super"
            and scope.me is not None)  # fmt: skip


def _aliases(node: ast.AST, me: Optional[str]) -> frozenset[str]:
    """The names *node* binds, every binding of which is ``<name> = <me>``."""
    if me is None:
        return frozenset()
    counted: Counter[str] = Counter()
    for one in _own(node):
        if (isinstance(one, ast.Assign) and len(one.targets) == 1 and isinstance(one.targets[0], ast.Name)
                and isinstance(one.value, ast.Name) and one.value.id == me):  # fmt: skip
            counted[one.targets[0].id] += 1
    bound = bound_in(node)
    return frozenset(name for name, count in counted.items() if name != me and len(bound.get(name, ())) == count)


def _nonlocal(node: ast.AST, name: str) -> bool:
    """Whether a scope inside *node* declares *name* nonlocal (it may rebind it)."""
    return any(isinstance(one, ast.Nonlocal) and name in one.names for one in ast.walk(node) if one is not node)


def _own(node: ast.AST) -> Iterable[ast.AST]:
    """*node*'s body, not the scopes inside it."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        one = stack.pop()
        yield one
        if not isinstance(one, (*_SCOPES, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(one))


def _loop_of(holder: ast.AST, binding: ast.AST) -> Optional[tuple[ast.expr, ast.expr]]:
    """The ``for`` (or comprehension generator) of *holder* whose target holds *binding*: its target and iterable."""
    loops: list[tuple[ast.expr, ast.expr]] = []
    if isinstance(holder, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        loops.extend((one.target, one.iter) for one in holder.generators)
    loops.extend((one.target, one.iter) for one in _own(holder) if isinstance(one, (ast.For, ast.AsyncFor)))
    for target, source in loops:
        if any(one is binding for one in ast.walk(target)):
            return target, source
    return None


def _spelled(value: object, keys: bool) -> Optional[list[str]]:
    """The strings a constant display hands a loop: a mapping's keys; a tuple's, list's or set's items (*keys*: only
    a mapping); None where any is not a string or the value is not read."""
    if isinstance(value, D.Mapping):
        held: Optional[Sequence[object]] = [one for one, _value in value.items]
    elif keys:
        held = None
    elif isinstance(value, tuple):
        held = value
    elif isinstance(value, D.Shape):
        held = value.items
    else:
        held = None
    if held is None or not all(isinstance(one, str) for one in held):
        return None
    return [str(one) for one in held]


# --- the build's hand-ins ------------------------------------------------------------------------------------------


def receivers_of(typed: Any) -> Receivers:
    """*typed*'s (core.types_mypy.Types) reading of a receiver: the classes of its instances or class objects, corpus
    and outside; None where no type is read -- mypy's Unknown (``Any`` included), or a type that holds any object or
    any class: ``object``, ``type``, an outside metaclass, a protocol or an ABC (*typed*.structural)."""
    from bamboo.codemap.core import types_mypy
    from bamboo.codemap.core.corpus import span_of

    def read(module: Module, node: ast.expr) -> Optional[Sequence[Union[DefKey, OutsideType]]]:
        found = typed.receiver_classes(span_of(module, node))
        if isinstance(found, types_mypy.Unknown):
            return None
        held = [one.cls if isinstance(one, types_mypy.ClassObject) else one for one in found]
        if any(_any_object(one, typed) for one in held):
            return None
        return [one for one in held if isinstance(one, (DefKey, OutsideType))]

    return read


def _any_object(one: object, typed: Any) -> bool:
    if isinstance(one, OutsideType):
        return one.fqname in ("builtins.object", "builtins.type") or one.fqname in typed.metaclasses
    return one in typed.structural


def constant_of(declared: Any) -> Constant:
    """*declared*'s (core.declared.Declared) value of the display an expression names, where its census shows it
    constant (Known); for a dict display whose values it does not read, its keys where the census shows them
    unchanged (:meth:`~bamboo.codemap.core.declared.Declared.keys_of`); None otherwise."""
    from bamboo.codemap.core.evaluator.run import Known

    def read(module: Module, node: ast.expr) -> Optional[object]:
        key = declared.key_of(module, node)
        if key is None:
            return None
        value = declared.value(key)
        if isinstance(value, Known):
            return value.value
        keys = declared.keys_of(key)  # a dict display whose values are not literals: its keys only
        return None if keys is None else D.Mapping(tuple((one, None) for one in keys))

    return read
