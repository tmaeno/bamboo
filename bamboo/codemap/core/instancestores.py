"""Stores into an instance that a logger walk's attribute step does not read: the instance-stores census the step
stops on (design_attrstop d1 / d2, the auditor's R1369 B, R1371, R1374; widened by design_iss d4, R1418 - R1422).

The walk binds ``<self>.<attr>`` to the plain ``<self>.<attr> = v`` stores of the family's methods
(panda.loggerbuild.WrapsWalk._attribute).  Any other store that may set the attribute is one the walk does not read,
so where one may reach the step's object the step stops (fail-closed, whatever the store holds).  The census, over the
corpus trees, once per build, counts each such store by its form (:data:`FORMS`, the stamp's closed list):

- by a computed name: :func:`~bamboo.codemap.core.declared.stored_by_name`'s forms with a name that is not a constant
  string -- ``setattr`` / ``delattr``, ``__setattr__`` / ``__delattr__`` bound or through a class
  (``object.__setattr__``, ``super().__setattr__``), a forwarder's call (SpecBase's ``_orig_setattr``) -- a store into
  ``x.__dict__`` or ``vars(x)`` by a computed key or through a changing method (``update``, ``setdefault``, ``pop``,
  ...), the whole ``__dict__`` replaced or deleted, and a store function taken as a value;
- through the class's own attribute code: a class defining ``__setattr__`` / ``__delattr__`` (its plain stores run its
  code) or ``__getattribute__`` / ``__getattr__`` (a read need not give what a store put there, R1379 (ii)); a
  descriptor at the attribute (``property`` and its kin, a class-body value with ``__get__`` / ``__set__`` /
  ``__delete__``); a class made by a decorator or a metaclass off the read lists (R1421 2); a ``__class__`` store,
  which marks the class moved to as well (R1422);
- where the walk does not read: those stores by a literal name, a tuple / for / with / augmented / del target, an
  alias of <self> (``me = self; me.logger = x``), a constant-name store on another receiver (``plugin.logger = x``), a
  class-body binding, and a ``__dict__`` taken as a value off the read-only list (R1420 3);
- each store's receiver:
  - ``<self>`` -- a method's first parameter (not a staticmethod's), never rebound, read in the method or a scope
    inside it that does not bind the name -- a local every binding of which is ``= <self>`` (an alias), or
    ``super()``: the method's class;
  - otherwise *receivers*, the build's reading of the receiver's type: each corpus class it names (an instance, or the
    class object: ``type[C]``) is marked -- the class, or with a known attribute the (class, attribute) pair -- and
    for an outside class every corpus class whose order holds it, since the object may be any of them (R1397 1:
    ``x: logging.Handler`` marks the corpus's Handler subclasses); an outside class no corpus class is below marks
    nothing (``argparse.Namespace``, a module);
  - no type read (``object``, ``Any``, ``type``, a protocol: *receivers* gives None) marks names, not classes: a
    known attribute its name; a computed name the keys or the items of a constant display the name is drawn from by
    a ``for`` (``for k, v in D.items()``), where the declared-constants census shows the display constant, or a
    dict display's keys unchanged where its values are not literals (*constant*); any other name marks every name.

A hit marks classes, (class, attribute) pairs, names, or every name.  :meth:`InstanceStores.stops`: a step stops where
its family (the classes its object may be, loggerbuild's related) holds a marked class, a class marked with the
step's attribute, or a class whose order is not read, or where its attribute is a marked name;
:meth:`InstanceStores.why` names its reason, the first cause in :data:`REASONS`' order among the marks that fire.
An annotation-only line of a class body binds nothing and marks nothing.

The premise instance-stores-seen (core.census) rests on this census.  What the census cannot see is its boundary
there: the files the corpus walks past (on the pins today a plugin factory's ``setattr(inst, key, value)`` per
configured key and two modules' ``__dict__`` stores, and the methods a corpus class inherits from a class in such a
file), a store function reached by a computed name, ``exec`` / ``eval`` text, code outside the pin (with the methods a
corpus class inherits from a class there), and test modules.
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
#: A ``__dict__`` / ``vars(x)`` used as a value on this list only reads it (R1420 3): its methods that read.
_DICT_READS = frozenset({"get", "items", "keys", "values", "copy"})
#: ... and the calls it may be handed to that only read it, by a resolved name (R1440 1, R1441): a builtin by its
#: bare name where the module binds that name nowhere (no def, class, import, assignment, parameter or other
#: binding in any scope) and holds no ``from M import *``; or ``json.dumps`` / ``copy.copy`` / ``copy.deepcopy``
#: spelled dotted where the module binds the head only by ``import json`` / ``import copy``.  Any other spelling
#: marks (fail-closed): an import alias (``import json as j``) is not read, nor ``from json import dumps``, nor a
#: corpus function of the name.
_BUILTIN_READERS = frozenset({"repr", "str", "dict", "len", "list", "tuple", "sorted", "set", "frozenset"})
_MODULE_READERS = frozenset({"json.dumps", "copy.copy", "copy.deepcopy"})
#: The methods that make a class-body value a descriptor, and the decorators and callables that make one (R1420 1).
_DESCRIPTOR_METHODS = frozenset({"__get__", "__set__", "__delete__"})
_DESCRIPTOR_MAKERS = frozenset({"property", "cached_property", "abstractproperty"})
#: The census's forms (closed; the stamp's ``forms``): the computed-name stores (declared.stored_by_name's kinds and
#: ``__dict__``), the class-wide dunders, how a class is made, its body's bindings, and the stores the walk does not
#: read -- a literal name, a target, an alias, another receiver, the whole object, a store function or a ``__dict__``
#: taken as a value (design_iss d4).
_TARGET_KINDS = ("tuple target", "for target", "with target", "augmented", "del")
FORMS = ("builtin", "dunder", "forwarder", "__dict__", *(f"defined {one}" for one in ("__setattr__", "__delattr__",
         "__getattribute__", "__getattr__")), "class decorator", "metaclass", "class-body binding", "descriptor",
         "literal builtin", "literal dunder", "literal forwarder", "literal __dict__", *_TARGET_KINDS,
         "alias of <self>", *(f"another receiver: {one}" for one in ("plain", *_TARGET_KINDS)), "__dict__ replaced",
         "__dict__ deleted", "__class__ store", "store function as a value", "__dict__ as a value")  # fmt: skip
#: The reasons a stopped step names, by what a reader checks, in the order one is chosen where several marks fire
#: (design_iss d4 step 4; R1418 1, R1420 2): the first cause in this order, not the only one.
COMPUTED_NAME = "stored by a computed name"
OWN_CODE = "run through the class's own attribute code"
NOT_READ = "stored where the walk does not read"
ORDER_NOT_READ = "class order not read"
REASONS = (COMPUTED_NAME, OWN_CODE, NOT_READ, ORDER_NOT_READ)
#: Each form's reason (every form of :data:`FORMS`).
FORM_REASONS: dict[str, str] = {
    **dict.fromkeys(("builtin", "dunder", "forwarder", "__dict__", "__dict__ replaced", "__dict__ deleted",
                     "store function as a value"), COMPUTED_NAME),
    **dict.fromkeys(("defined __setattr__", "defined __delattr__", "defined __getattribute__", "defined __getattr__",
                     "descriptor", "class decorator", "metaclass", "__class__ store"), OWN_CODE),
}  # fmt: skip
#: What adds no attribute code, so does not mark its class (R1421 2): a class decorator, a metaclass.
_READ_DECORATORS = frozenset({"total_ordering", "final"})
_READ_METACLASSES = frozenset({"abc.ABCMeta", "enum.EnumMeta", "enum.EnumType"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)  # fmt: skip


@dataclass
class InstanceStores:
    """What :func:`census` read: the marked classes, (class, attribute) pairs and names, each with its sites
    (``path:line form``); the sites that mark every name; the classes whose order is not read; the counts by form and
    by how the receiver was read; every hit with its marks (the stamp's census, design_iss d4); the annotation-only
    lines of class bodies (``path``, line, name), which bind nothing and mark nothing (R1421 2)."""

    classes: dict[DefKey, list[str]] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)
    every_name: list[str] = field(default_factory=list)
    unordered: frozenset[DefKey] = frozenset()
    counts: Counter[str] = field(default_factory=Counter)
    pairs: dict[tuple[DefKey, str], list[str]] = field(default_factory=dict)
    hits: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[tuple[str, int, str]] = field(default_factory=list)
    #: each mark's reasons -- ("class", cls), ("pair", cls, attr), ("name", name), ("every",) -- by its hits' forms;
    #: a mark with none recorded (one made by hand) reads as a computed-name store
    reasons: dict[tuple, set[str]] = field(default_factory=dict)

    def stops(self, family: Iterable[DefKey], attr: str) -> bool:
        """Whether an attribute step reading *attr* of an object of one of *family* stops."""
        return self.why(family, attr) is not None

    def why(self, family: Iterable[DefKey], attr: str) -> Optional[str]:
        """The reason an attribute step reading *attr* of an object of one of *family* stops -- the first cause in
        :data:`REASONS`' order among the marks that fire -- or None where it does not stop."""
        found: set[str] = set()
        if self.every_name:
            found |= self.reasons.get(("every",), {COMPUTED_NAME})
        if attr in self.names:
            found |= self.reasons.get(("name", attr), {COMPUTED_NAME})
        for one in family:
            if one in self.classes:
                found |= self.reasons.get(("class", one), {COMPUTED_NAME})
            if (one, attr) in self.pairs:
                found |= self.reasons.get(("pair", one, attr), {NOT_READ})
            if one in self.unordered:
                found.add(ORDER_NOT_READ)
        return next((one for one in REASONS if one in found), None)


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
    metaclass: Callable[[DefKey], Optional[str]] = lambda key: None,
) -> InstanceStores:
    """The census over *trees* (the corpus).  *key_of*: a class's key; *classes*: the corpus classes, whose orders
    *mro* reads (a class it gives no tuple for is unordered); *receivers*, *constant*: the module docstring's;
    *metaclass*: a class's metaclass as mypy computes it (declared or inherited), None for ``type``."""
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
    # the corpus classes whose own body makes a value a descriptor (a class-body value of that class, R1420 1 (ii))
    descriptors = {key for _module, tree in trees for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                   if (key := key_of(node)) is not None
                   and any(isinstance(one, _FUNCTIONS) and one.name in _DESCRIPTOR_METHODS for one in node.body)}
    for module, tree in trees:
        held = _Census(found, module, tree, key_of, receivers, constant, forwards, below)
        held.metaclass, held.descriptors = metaclass, descriptors
        held.visit(tree, _Scope(scopes=(tree,)))
    return found


class _Census:
    def __init__(self, found: InstanceStores, module: Module, tree: ast.AST,
                 key_of: Callable[[ast.ClassDef], Optional[DefKey]], receivers: Receivers, constant: Constant,
                 forwards: dict, below: dict[OutsideType, list[DefKey]]) -> None:  # fmt: skip
        self.found, self.module, self.key_of = found, module, key_of
        self.receivers, self.constant, self.forwards, self.below = receivers, constant, forwards, below
        self.metaclass: Callable[[DefKey], Optional[str]] = lambda key: None
        self.descriptors: set[DefKey] = set()
        #: each node's parent, and the nodes in call position (a store function used as a value is neither)
        self.parents = {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        self.called = {id(one.func) for one in ast.walk(tree) if isinstance(one, ast.Call)}
        #: the names the module binds anywhere, how many of those bindings are a plain ``import x``, and whether it
        #: holds a ``from M import *`` (the readers rule, R1441)
        self.bindings, self.plain_imports, self.star = _bindings(tree)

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
        self._made(node, key)
        self._class_body(node, key)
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

    # --- a class: how it is made, what its body binds (R1420 1, R1421 2) ---

    def _made(self, node: ast.ClassDef, key: Optional[DefKey]) -> None:
        """A class a decorator or a metaclass makes may run attribute code its body does not spell: each one off the
        read lists marks the class."""
        for one in node.decorator_list:
            name = _dotted(one.func if isinstance(one, ast.Call) else one)
            if name.rsplit(".", 1)[-1] not in _READ_DECORATORS:
                self.found.counts["class decorator"] += 1
                self._mark_class(key, node.lineno, "class decorator", name or "?")
        meta = self.metaclass(key) if key is not None else None
        if meta is not None and meta not in _READ_METACLASSES:
            self.found.counts["metaclass"] += 1
            self._mark_class(key, node.lineno, "metaclass", meta)

    def _class_body(self, node: ast.ClassDef, key: Optional[DefKey]) -> None:
        """Every name the class body binds is a value a read may give where no instance store ran -- a class value, a
        method, a nested class, a descriptor: each marks the pair (class, name).  An annotation-only line binds
        nothing and is kept apart."""
        for one in node.body:
            if isinstance(one, ast.AnnAssign) and one.value is None and isinstance(one.target, ast.Name):
                self.found.annotations.append((self.module.path, one.lineno, one.target.id))
        for name, bindings in bound_in(node).items():
            for binding in bindings:
                parent = self.parents.get(id(binding))
                if isinstance(parent, ast.AnnAssign) and parent.value is None:
                    continue  # an annotation binds nothing at runtime (R1421 2)
                line = getattr(binding, "lineno", node.lineno)
                form = "descriptor" if self._descriptor(binding) else "class-body binding"
                self.found.counts[form] += 1
                if key is None:
                    self._hit(line, form, every=True)
                else:
                    self._hit(line, form, pairs=[(key, name, "")])

    def _descriptor(self, binding: ast.AST) -> bool:
        """Whether a class-body binding makes a descriptor: a def decorated property / cached_property / a setter, or
        a value made by one, or a value of a corpus class defining __get__ / __set__ / __delete__."""
        if isinstance(binding, _FUNCTIONS):
            return any(_dotted(one.func if isinstance(one, ast.Call) else one).rsplit(".", 1)[-1]
                       in (*_DESCRIPTOR_MAKERS, "setter", "getter", "deleter") for one in binding.decorator_list)
        parent = self.parents.get(id(binding))
        value = getattr(parent, "value", None) if isinstance(parent, (ast.Assign, ast.AnnAssign)) else None
        if value is None:
            return False
        if isinstance(value, ast.Call) and _dotted(value.func).rsplit(".", 1)[-1] in _DESCRIPTOR_MAKERS:
            return True
        typed = self.receivers(self.module, value)
        return bool(typed) and any(one in self.descriptors for one in typed or () if isinstance(one, DefKey))

    # --- one node ---

    def _read(self, node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, ast.Call):
            placed = stored_by_name(node, self.forwards)
            if placed is not None and not _constant_name(placed.name):
                self._store(placed.receiver, placed.name, node.lineno, placed.kind, scope)
            elif placed is not None and placed.receiver is not None and isinstance(placed.name, ast.Constant):
                self._attr_store(placed.receiver, str(placed.name.value), node.lineno, f"literal {placed.kind}",
                                 scope)  # fmt: skip
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _DICT_CHANGES:
                held = _dict_of(node.func.value)
                if held is not None:
                    self._store(held, None, node.lineno, "__dict__", scope)
            elif (isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2
                  and isinstance(node.args[1], ast.Constant) and node.args[1].value in STORE_DUNDERS):  # fmt: skip
                self._function_value(node.args[0], node.lineno, scope)  # getattr(x, "__setattr__"): a bound one
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            if isinstance(node, ast.AnnAssign) and node.value is None:
                return  # an annotation binds nothing
            how = "augmented" if isinstance(node, ast.AugAssign) else "del" if isinstance(node, ast.Delete) else "plain"
            for target in node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]:
                self._target(target, node, how, scope)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            self._target(node.target, node, "for target", scope)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    self._target(item.optional_vars, node, "with target", scope)
        elif isinstance(node, ast.Name) and node.id in ("setattr", "delattr") and id(node) not in self.called:
            if isinstance(node.ctx, ast.Load):
                self.found.counts["store function as a value"] += 1
                self._hit(node.lineno, "store function as a value", every=True)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            builtin = node.attr in ("setattr", "delattr") and _dotted(node.value) == "builtins"
            if builtin and id(node) not in self.called:
                self.found.counts["store function as a value"] += 1
                self._hit(node.lineno, "store function as a value", every=True)
            elif node.attr in STORE_DUNDERS and id(node) not in self.called:
                self._function_value(node.value, node.lineno, scope)
            elif node.attr == "__dict__":
                self._dict_value(node, node.value, scope)
        if isinstance(node, ast.Call) and (held := _dict_of(node)) is not None:
            self._dict_value(node, held, scope)

    def _target(self, target: ast.expr, node: ast.AST, how: str, scope: _Scope) -> None:
        """Every attribute a store's target names: a plain `<self>.<attr> = v` is the walk's (WrapsWalk._stores);
        anything else -- a tuple / for / with / augmented / del target, an alias of <self>, another receiver, a
        literal `__dict__` key, the whole `__dict__` or `__class__` -- the census counts."""
        line = getattr(node, "lineno", getattr(target, "lineno", 0))
        stack = [(target, how)]
        while stack:
            one, kind = stack.pop()
            if isinstance(one, (ast.Tuple, ast.List)):
                stack.extend((each, "tuple target" if kind == "plain" else kind) for each in one.elts)
            elif isinstance(one, ast.Starred):
                stack.append((one.value, kind))
            elif isinstance(one, ast.Subscript):
                held = _dict_of(one.value)
                if held is not None and not _constant_name(one.slice):
                    self._store(held, one.slice, line, "__dict__", scope)
                elif held is not None and isinstance(one.slice, ast.Constant):
                    self._attr_store(held, str(one.slice.value), line, "literal __dict__", scope)
            elif isinstance(one, ast.Attribute):
                self._attribute_target(one, node, line, kind, scope)

    def _attribute_target(self, target: ast.Attribute, node: ast.AST, line: int, kind: str, scope: _Scope) -> None:
        if target.attr == "__dict__":
            self._whole(target.value, line, "__dict__ deleted" if kind == "del" else "__dict__ replaced", scope)
        elif target.attr == "__class__":
            value = getattr(node, "value", None) if kind == "plain" else None
            moved = self.receivers(self.module, value) if value is not None else None
            also = None if moved is None else [one for one in moved if isinstance(one, DefKey)]
            self._whole(target.value, line, "__class__ store", scope, also)  # R1422: C's family too
        elif (kind == "plain" and scope.cls is not None and isinstance(target.value, ast.Name)
              and target.value.id == scope.me):  # fmt: skip
            return  # the walk reads it
        elif scope.cls is not None and _is_self(target.value, scope):
            self._attr_store(target.value, target.attr, line, "alias of <self>" if kind == "plain" else kind, scope)
        else:
            self._attr_store(target.value, target.attr, line, f"another receiver: {kind}", scope)

    def _function_value(self, receiver: ast.expr, line: int, scope: _Scope) -> None:
        """A store function taken as a value (an alias, a partial, handed on): through a class -- `object`, `type(x)`
        -- it may store on any object: every name; bound, on its receiver's classes (R1421 3)."""
        self.found.counts["store function as a value"] += 1
        through = (isinstance(receiver, ast.Name) and receiver.id in ("object", "type")) or (
            isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) and receiver.func.id == "type")
        if through:
            self._hit(line, "store function as a value", every=True)
        else:
            self._whole(receiver, line, "store function as a value", scope, count=False)

    def _dict_value(self, node: ast.expr, receiver: ast.expr, scope: _Scope) -> None:
        """A `__dict__` / `vars(x)` used as a value: read-only on the list (R1420 3), else it marks."""
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.Subscript) and parent.value is node:
            return  # an item read, or a store the target rule counts
        if isinstance(parent, ast.Attribute) and parent.value is node:
            if parent.attr in _DICT_READS or parent.attr in _DICT_CHANGES:
                return  # a read, or a change the call rule counts
        elif isinstance(parent, ast.Call) and node in parent.args:
            if self._reader(parent.func):
                return
        elif isinstance(parent, ast.Compare) and node in parent.comparators:
            if all(isinstance(op, (ast.In, ast.NotIn)) for op in parent.ops):
                return
        elif isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is node:
            return
        elif isinstance(parent, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)) and node is not getattr(
                parent, "value", None):  # fmt: skip
            return  # a target: the target rule counts it
        line = getattr(node, "lineno", 0)
        self._whole(receiver, line, "__dict__ as a value", scope)

    def _reader(self, func: ast.expr) -> bool:
        """Whether a call to *func* only reads a ``__dict__`` handed to it: :data:`_BUILTIN_READERS` by a bare name the
        module binds nowhere, :data:`_MODULE_READERS` under a head bound only by a plain import; never where the module
        holds a star import (R1441)."""
        if self.star:
            return False
        name = _dotted(func)
        if name in _BUILTIN_READERS:
            return self.bindings[name] == 0
        head = name.split(".", 1)[0]
        return name in _MODULE_READERS and self.bindings[head] == self.plain_imports[head] > 0

    # --- marking ---

    def _hit(self, line: int, form: str, *, classes: Sequence[tuple[DefKey, str]] = (),
             pairs: Sequence[tuple[DefKey, str, str]] = (), names: Sequence[str] = (), every: bool = False,
             detail: str = "") -> None:  # fmt: skip
        site = f"{self.module.path}:{line} {form}{f' {detail}' if detail else ''}"
        reason = FORM_REASONS.get(form, NOT_READ)
        for cls, note in classes:
            self.found.classes.setdefault(cls, []).append(site + note)
            self.found.reasons.setdefault(("class", cls), set()).add(reason)
        for cls, attr, note in pairs:
            self.found.pairs.setdefault((cls, attr), []).append(site + note)
            self.found.reasons.setdefault(("pair", cls, attr), set()).add(reason)
        for name in names:
            self.found.names.setdefault(name, []).append(site)
            self.found.reasons.setdefault(("name", name), set()).add(reason)
        if every:
            self.found.every_name.append(site)
            self.found.reasons.setdefault(("every",), set()).add(reason)
        self.found.hits.append({"module": self.module.path, "line": line, "form": form, **({"detail": detail} if detail
                                else {}), "marks": {  # fmt: skip
            "classes": sorted(f"{cls.module.path}:{cls.qualname}" for cls, _note in classes),
            "pairs": sorted(f"{cls.module.path}:{cls.qualname}.{attr}" for cls, attr, _note in pairs),
            "names": sorted(names), "every name": every}})

    def _classes_of(self, receiver: Optional[ast.expr], scope: _Scope) -> Optional[list[tuple[DefKey, str]]]:
        """The corpus classes an object at *receiver* may be, each with a note on how it was reached: <self>'s class;
        each class its type reads to, and those below an outside one (R1397 1); None where no type is read (the
        names rule's case)."""
        if receiver is not None and scope.cls is not None and _is_self(receiver, scope):
            self.found.counts["receiver <self>"] += 1
            return [(scope.cls, "")]
        typed = self.receivers(self.module, receiver) if receiver is not None else None
        if typed is None:
            self.found.counts["receiver untyped"] += 1
            return None
        self.found.counts["receiver typed"] += 1
        found: list[tuple[DefKey, str]] = []
        for one in typed:
            if isinstance(one, OutsideType):  # an outside class: any corpus class below it may be the object
                self.found.counts["receiver outside-typed"] += 1
                found.extend((cls, f" below {one.fqname}") for cls in self.below.get(one, ()))
            else:
                found.append((one, ""))
        return found

    def _store(self, receiver: Optional[ast.expr], name: Optional[ast.expr], line: int, form: str,
               scope: _Scope) -> None:  # fmt: skip
        """A store by a computed name: the receiver's classes, else the names rule's names, else every name."""
        self.found.counts[form] += 1
        held = self._classes_of(receiver, scope)
        if held is not None:
            self._hit(line, form, classes=held)
            return
        names = self._names(name, scope) if name is not None else None
        if names is None:
            self._hit(line, form, every=True)
        else:
            self._hit(line, form, names=names)

    def _attr_store(self, receiver: ast.expr, attr: str, line: int, form: str, scope: _Scope) -> None:
        """A store to a known attribute the walk does not read: the pair (class, attr) for each of the receiver's
        classes, else the name (R1418 2, R1420 1)."""
        self.found.counts[form] += 1
        held = self._classes_of(receiver, scope)
        if held is None:
            self._hit(line, form, names=[attr])
        else:
            self._hit(line, form, pairs=[(cls, attr, note) for cls, note in held])

    def _whole(self, receiver: ast.expr, line: int, form: str, scope: _Scope,
               also: Optional[Sequence[DefKey]] = (), count: bool = True) -> None:  # fmt: skip
        """A store to the whole object (`__dict__` replaced or deleted, `__class__`, a store function or a
        `__dict__` taken as a value): the receiver's classes, with *also*'s (None: a class not read), else every
        name (R1421 1, R1422)."""
        if count:
            self.found.counts[form] += 1
        held = self._classes_of(receiver, scope)
        if held is None or also is None:
            self._hit(line, form, every=True)
        else:
            self._hit(line, form, classes=[*held, *((one, " (moved to)") for one in also)])

    def _mark_class(self, cls: Optional[DefKey], line: int, form: str, detail: str = "") -> None:
        if cls is None:
            self._hit(line, form, every=True, detail=detail)  # a class the index does not key: so everything
        else:
            self._hit(line, form, classes=[(cls, "")], detail=detail)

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


def _dotted(node: ast.expr) -> str:
    """A name or a dotted attribute chain as spelled (``functools.total_ordering``); ``""`` for any other form."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return ".".join([node.id, *reversed(parts)])


def _bindings(tree: ast.AST) -> tuple[Counter[str], Counter[str], bool]:
    """Every binding of a name anywhere in *tree*, by name; those that are a plain ``import x`` (no alias, its head);
    and whether *tree* holds a ``from M import *``."""
    bound: Counter[str] = Counter()
    plain: Counter[str] = Counter()
    star = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound[node.name] += 1
        elif isinstance(node, ast.Import):
            for one in node.names:
                head = one.asname or one.name.split(".", 1)[0]
                bound[head] += 1
                plain[head] += one.asname is None
        elif isinstance(node, ast.ImportFrom):
            for one in node.names:
                star = star or one.name == "*"
                bound[one.asname or one.name] += 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound[node.id] += 1
        elif isinstance(node, ast.arg):
            bound[node.arg] += 1
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound[node.name] += 1
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound[node.name] += 1
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound[node.rest] += 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                bound[name] += 1  # declared here, so bound somewhere it may not be read
    return bound, plain, star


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
