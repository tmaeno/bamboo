"""Every form that stores an attribute on an object, read off a module's tree (spec v0.45 11.1 Write; the map's M2 step 2).

One reader for every user: the Write records (panda/writes.py) and the column-method census's "no other store" check
(panda/columnmethods.py).  The forms, as PanDA writes them (pin s, tests left out: M2 step 2's count, R735):

- an attribute target of an assignment, annotated (with a value) or augmented, unpacked out of a tuple / list /
  starred target; of ``with ... as obj.a`` and ``for obj.a in ...`` (kind assign);
- ``setattr(obj, name, value)`` and ``obj.__setattr__(name, value)``: through the class's own ``__setattr__``;
- ``object.__setattr__(obj, name, value)``, ``super().__setattr__(name, value)`` and SpecBase's alias
  ``obj._orig_setattr(name, value)``: past the class's ``__setattr__`` (``via`` "object": no change tracking, no side
  write);
- ``obj.__dict__[name] = value``: into the instance dict (``via`` "dict").

The name is the constant where the form writes one, else None with its expression kept.  A ``del obj.a`` stores no
value and is not one; a class body's own bindings are names, not attributes, and are not ones.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

#: SpecBase's alias for the plain object store (pandacommon's base.py): ``self._orig_setattr(name, value)``.
OBJECT_ALIASES = ("_orig_setattr",)


@dataclass(frozen=True)
class StoreSite:
    """One store: *node* the statement or call that stores; *receiver* the object stored on (None: the method's own
    object, ``super().__setattr__``); *name* the attribute where written as a constant, else None and *name_expr*;
    *value* the value stored, None where it is a part not written alone (an unpacked part, a ``with`` / ``for``
    target); *form* how; *via* "object" or "dict" where the class's ``__setattr__`` is passed."""

    node: ast.AST
    receiver: Optional[ast.expr]
    name: Optional[str]
    name_expr: Optional[ast.expr]
    value: Optional[ast.expr]
    form: str
    via: Optional[str] = None
    augmented: bool = False
    #: a form the reader does not read (R742 2, :func:`unread_sites`): its names are not known; a None *receiver* here
    #: is an object not known, not the method's own
    unread: bool = False

    @property
    def kind(self) -> str:
        """Spec 11.1's Write kind: assign for an assignment's target, setattr for a store by a name argument."""
        return "assign" if self.form in ("assign", "with", "for") else "setattr"


def _name(node: Optional[ast.expr]) -> tuple[Optional[str], Optional[ast.expr]]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, None
    return None, node


def _targets(target: ast.expr, value: Optional[ast.expr]) -> Iterator[tuple[ast.Attribute, Optional[ast.expr]]]:
    """The attribute targets of *target*, each with the part of *value* it takes where the value is a display of the
    same shape, else None."""
    if isinstance(target, ast.Attribute) and isinstance(target.ctx, ast.Store):
        yield target, value
    elif isinstance(target, (ast.Tuple, ast.List)):
        parts = list(value.elts) if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts) else None
        starred = any(isinstance(one, ast.Starred) for one in target.elts)
        for i, one in enumerate(target.elts):
            yield from _targets(one, parts[i] if parts is not None and not starred else None)
    elif isinstance(target, ast.Starred):
        yield from _targets(target.value, None)


def store_sites(tree: ast.AST) -> Iterator[StoreSite]:
    """Every attribute store in *tree* (see the module), in ast.walk's order."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:  # `a.x = b.y = v`: each target takes the whole value
                for attr, part in _targets(target, node.value):
                    yield StoreSite(node, attr.value, attr.attr, None, part, "assign")
                yield from _dict_stores(node, target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            for attr, part in _targets(node.target, node.value):
                yield StoreSite(node, attr.value, attr.attr, None, part, "assign")
            yield from _dict_stores(node, node.target, node.value)
        elif isinstance(node, ast.AugAssign):
            for attr, part in _targets(node.target, node.value):
                yield StoreSite(node, attr.value, attr.attr, None, part, "assign", augmented=True)
            yield from _dict_stores(node, node.target, node.value, augmented=True)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    for attr, _part in _targets(item.optional_vars, None):
                        yield StoreSite(node, attr.value, attr.attr, None, None, "with")
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            for attr, _part in _targets(node.target, None):
                yield StoreSite(node, attr.value, attr.attr, None, None, "for")
        elif isinstance(node, ast.Call):
            found = _call_store(node)
            if found is not None:
                yield found


def _dict_stores(node: ast.AST, target: ast.expr, value: Optional[ast.expr], augmented: bool = False) -> Iterator[StoreSite]:
    if (isinstance(target, ast.Subscript) and isinstance(target.ctx, ast.Store) and isinstance(target.value, ast.Attribute)
            and target.value.attr == "__dict__"):  # fmt: skip
        name, name_expr = _name(target.slice)
        yield StoreSite(node, target.value.value, name, name_expr, value, "__dict__", via="dict", augmented=augmented)


def _call_store(node: ast.Call) -> Optional[StoreSite]:
    func = node.func
    if isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 3 and not node.keywords:
        name, name_expr = _name(node.args[1])
        return StoreSite(node, node.args[0], name, name_expr, node.args[2], "setattr")
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr == "__setattr__":
        owner = func.value
        if isinstance(owner, ast.Name) and owner.id == "object":
            if len(node.args) < 3:
                return None
            name, name_expr = _name(node.args[1])
            return StoreSite(node, node.args[0], name, name_expr, node.args[2], "object.__setattr__", via="object")
        if len(node.args) < 2:
            return None
        name, name_expr = _name(node.args[0])
        if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name) and owner.func.id == "super":
            return StoreSite(node, None, name, name_expr, node.args[1], "super().__setattr__", via="object")
        return StoreSite(node, owner, name, name_expr, node.args[1], "__setattr__")
    if func.attr in OBJECT_ALIASES and len(node.args) >= 2:
        name, name_expr = _name(node.args[0])
        return StoreSite(node, func.value, name, name_expr, node.args[1], func.attr, via="object")
    return None


#: The methods whose call reads a mapping and changes nothing (R740 2).
READ_METHODS = ("items", "keys", "values", "get")


def _read_only_positions(tree: ast.AST) -> set[int]:
    """The ids of the expressions of *tree* in a read-only position (R740 2): iterated (a for / comprehension's
    iterable), subscripted in a load, the right side of ``in`` / ``not in``, ``len(...)``'s one argument, and the
    receiver of ``.items()`` / ``.keys()`` / ``.values()`` / ``.get()`` called."""
    allowed: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            allowed.add(id(node.iter))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            allowed.add(id(node.value))
        elif isinstance(node, ast.Compare):
            allowed.update(
                id(comp) for op, comp in zip(node.ops, node.comparators, strict=True) if isinstance(op, (ast.In, ast.NotIn))
            )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "len" and len(node.args) == 1 and not node.keywords:
                allowed.add(id(node.args[0]))
            elif isinstance(node.func, ast.Attribute) and node.func.attr in READ_METHODS:
                allowed.add(id(node.func.value))
    return allowed


def read_only_everywhere(trees: Iterable[ast.AST], name: str) -> bool:
    """Whether every reference to *name* in *trees* reads it and changes nothing (R740 2): an attribute named *name*,
    a bare name *name* or a ``from ... import name as alias`` alias, each in a read-only position
    (:func:`_read_only_positions`).  A binding of the name as a class or module body's one-target assignment is its
    definition, not a use.  Anything else -- an alias (``m = name``), an argument to another call (the callee may
    change it), a store, ``del`` -- is not read-only.  By name, over every tree: a same-named reference elsewhere
    counts too (fail-closed)."""
    for tree in trees:
        aliases = {name}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                aliases.update(one.asname for one in node.names if one.name == name and one.asname)
        allowed = _read_only_positions(tree)
        refs: list[ast.AST] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef)):
                for st in node.body:
                    if isinstance(st, (ast.Assign, ast.AnnAssign)):
                        targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                        if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id in aliases:
                            allowed.add(id(targets[0]))
            if (isinstance(node, ast.Attribute) and node.attr == name) or (isinstance(node, ast.Name) and node.id in aliases):
                refs.append(node)
        if any(id(one) not in allowed for one in refs):
            return False
    return True


def unread_sites(tree: ast.AST) -> Iterator[StoreSite]:
    """The forms that may store attributes which :func:`store_sites` does not read (R742 2), each a StoreSite with
    ``unread`` set and no name -- an open Write on its receiver's classes, or on every class where it has none:
    - an object's instance dict, ``vars(obj)`` or ``obj.__dict__``, used other than read-only (a read-only position,
      R740 2; ``obj.__dict__[k] = v`` is a form read): ``vars(obj)[k] = v``, ``obj.__dict__.update(...)``, handed to a
      call or bound to a name (an alias the dict is changed through), ``obj.__dict__ = ...``;
    - ``setattr``, ``__setattr__`` or ``_orig_setattr`` not called where it is named: bound to a name, handed to a call
      (``functools.partial(setattr, ...)``, ``map(setattr, ...)``) -- the object it stores on is not known."""
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    allowed = _read_only_positions(tree)
    read_dict_stores = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Attribute)
        and node.value.attr == "__dict__"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "setattr" and isinstance(node.ctx, ast.Load) and id(node) not in called:
            yield StoreSite(node, None, None, None, None, "setattr not called", unread=True)
        elif (isinstance(node, ast.Attribute) and node.attr in ("__setattr__", *OBJECT_ALIASES)
                and isinstance(node.ctx, ast.Load) and id(node) not in called):  # fmt: skip
            yield StoreSite(node, None, None, None, None, f"{node.attr} not called", unread=True)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars"
                and len(node.args) == 1 and not node.keywords and id(node) not in allowed):  # fmt: skip
            yield StoreSite(node, node.args[0], None, None, None, "vars() not read-only", via="dict", unread=True)
        elif isinstance(node, ast.Attribute) and node.attr == "__dict__":
            if isinstance(node.ctx, ast.Store):
                yield StoreSite(node, node.value, None, None, None, "__dict__ replaced", via="dict", unread=True)
            elif id(node) not in allowed and id(node) not in read_dict_stores:
                yield StoreSite(node, node.value, None, None, None, "__dict__ not read-only", via="dict", unread=True)
