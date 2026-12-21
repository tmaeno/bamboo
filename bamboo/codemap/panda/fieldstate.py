"""The fields of ``self`` a class's tests read, and every change of them its methods make
(:class:`~bamboo.codemap.core.models.FieldState`).

A kill ends a run, and the master's next steps go by what the kill's chain changed: DaemonMaster re-queues a daemon
only where ``msg_ongoing or dem_running`` is false for its entry of ``self.dem_run_map``, and spawns a worker where
``len(self.worker_pool)`` is short.  Asked of the classes on a kill's ways
(:class:`~bamboo.codemap.core.models.ProcessKill`): for each test of their methods, the fields it reads -- through locals
bound to them, and keys of a field's entries read through a local bound to an entry (``dem_run_attrs =
self.dem_run_map[dem_name]``) --, and each statement of the class's methods changing one: ``=`` to it, to an entry or
to a key of an entry, a method of its object changing it, ``del``, and an entry built whole with the key before it is
put in the field (``_make_dem_run_map``).
"""

from __future__ import annotations

import ast
import logging
from typing import Iterable, Optional, Sequence

from bamboo.codemap.core import pathcond
from bamboo.codemap.core.calls import def_ids, own_nodes
from bamboo.codemap.core.corpus import base_name
from bamboo.codemap.core.models import (
    CHANGE_CALL,
    CHANGE_DELETE,
    CHANGE_ENTRY,
    CHANGE_STORE,
    FieldChange,
    FieldState,
    SourceModule,
)
from bamboo.codemap.panda import stores

logger = logging.getLogger(__name__)

#: The methods of a list, a dict or a set changing it.
_CHANGERS = frozenset(
    {"append", "extend", "insert", "remove", "pop", "clear", "add", "discard", "update", "popitem", "setdefault"}
)


def _self_attribute(node: ast.AST) -> Optional[str]:
    """``F`` where *node* is ``self.F``."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _key(node: ast.AST) -> Optional[str]:
    """The string a subscript is taken with, where it is a literal."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _bindings(func: ast.AST, name: str) -> list[ast.expr]:
    """The values *func*'s own statements bind the local *name* to: ``name = value``, ``name: T = value``."""
    found = []
    for node in own_nodes(func):
        if isinstance(node, ast.Assign) and any(isinstance(one, ast.Name) and one.id == name for one in node.targets):
            found.append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if node.value is not None:
                found.append(node.value)
    return found


def _bound_elsewhere(func: ast.AST, name: str) -> bool:
    """Whether *func* binds *name* other than by ``=``: a loop, a ``with``, an import, a parameter, ``:=``."""
    args = getattr(func, "args", None)
    if args is not None and name in {one.arg for one in [*args.posonlyargs, *args.args, *args.kwonlyargs]}:
        return True
    for node in own_nodes(func):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(node.target)):
                return True
        elif isinstance(node, ast.NamedExpr) and node.target.id == name:
            return True
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            if any(isinstance(one, ast.Name) and one.id == name for one in ast.walk(node.optional_vars)):
                return True
    return False


def _entry_of(func: ast.AST, node: ast.AST) -> Optional[str]:
    """``F`` where *node* is an entry of ``self.F``: ``self.F[k]``, or a local every binding of which is one."""
    if isinstance(node, ast.Subscript):
        return _self_attribute(node.value)
    if isinstance(node, ast.Name) and not _bound_elsewhere(func, node.id):
        fields = {
            _entry_of(func, value) if isinstance(value, ast.Subscript) else None for value in _bindings(func, node.id)
        }
        if len(fields) == 1:
            return fields.pop()
    return None


def _reads(func: ast.AST, expression: ast.AST, seen: frozenset[str] = frozenset()) -> set[tuple[str, str]]:
    """``(F, key)`` of each field of ``self`` *expression* reads, ``key`` the key of its entries read or empty: through
    a local bound once by ``=`` and nothing else, and a key through a local bound only to entries of the field."""
    found: set[tuple[str, str]] = set()
    stack = [expression]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Subscript) and (key := _key(node.slice)) is not None:
            field = _entry_of(func, node.value)
            if field is not None:
                found.add((field, key))
                continue
        field = _self_attribute(node)
        if field is not None:
            found.add((field, ""))
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in seen:
            values = _bindings(func, node.id)
            if len(values) == 1 and not _bound_elsewhere(func, node.id):
                found |= _reads(func, values[0], seen | {node.id})
            continue
        stack.extend(ast.iter_child_nodes(node))
    return found


def _tests(func: ast.AST) -> Iterable[tuple[int, ast.expr]]:
    for node in own_nodes(func):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            yield node.lineno, node.test


def _put_in_field(func: ast.AST, name: str, field: str) -> bool:
    """Whether *func* puts the local *name* in ``self.<field>``: as an entry of it, or of a local it binds the field
    to (``dem_run_map[dem] = attrs`` ... ``self.dem_run_map = dem_run_map``)."""
    holders = {
        one.value.id
        for node in own_nodes(func)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Name)
        and node.value.id == name
        for one in node.targets
        if isinstance(one, ast.Subscript) and isinstance(one.value, ast.Name)
    } | {
        "self"
        for node in own_nodes(func)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Name)
        and node.value.id == name
        and any(isinstance(one, ast.Subscript) and _self_attribute(one.value) == field for one in node.targets)
    }
    if "self" in holders:
        return True
    return any(
        _self_attribute(one) == field and isinstance(node.value, ast.Name) and node.value.id in holders
        for node in own_nodes(func)
        if isinstance(node, ast.Assign)
        for one in node.targets
    )


def _changes(owner: str, func: ast.AST, field: str, key: str) -> list[FieldChange]:
    found: list[FieldChange] = []

    def change(statement: ast.stmt, how: str, value: ast.AST) -> None:
        found.append(
            FieldChange(
                owner=owner,
                line=statement.lineno,
                how=how,
                value=ast.unparse(value),
                conditions=pathcond.arm_condition(statement),
            )
        )

    for node in own_nodes(func):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            for target in targets:
                if key:
                    if isinstance(target, ast.Subscript) and _key(target.slice) == key:
                        if _entry_of(func, target.value) == field:
                            change(node, CHANGE_STORE, value)  # type: ignore[arg-type]
                        elif isinstance(target.value, ast.Name) and _put_in_field(func, target.value.id, field):
                            change(node, CHANGE_ENTRY, value)  # type: ignore[arg-type]
                    elif (
                        isinstance(target, ast.Subscript)
                        and _self_attribute(target.value) == field
                        and isinstance(value, ast.Dict)
                    ):
                        for one, held in zip(value.keys, value.values, strict=True):
                            if one is not None and _key(one) == key:
                                change(node, CHANGE_ENTRY, held)
                elif isinstance(target, ast.Subscript) and _self_attribute(target.value) == field:
                    # an entry of the field stored whole by a key not read; a store of the field itself is
                    # :func:`_own_stores`' (the shared store reader's, step 7 batch 3)
                    change(node, CHANGE_STORE, value)  # type: ignore[arg-type]
        elif not key and isinstance(node, ast.Delete):
            if any(isinstance(one, ast.Subscript) and _self_attribute(one.value) == field for one in node.targets):
                change(node, CHANGE_DELETE, node)
        elif (
            not key
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in _CHANGERS
            and _self_attribute(node.value.func.value) == field
        ):
            change(node, CHANGE_CALL, node.value)
    return found


#: The store forms whose FieldChange.value is the store as written: no one expression is the value stored (an unpacked
#: part takes one element of the right side, a for target each element, a with target ``__enter__``'s result; R1461).
_WRITTEN_FORMS = ("unpacked", "for", "with")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _self_name(method: ast.AST) -> Optional[str]:
    """A method's own object's name: its first parameter, where it has one; a staticmethod or a classmethod has none."""
    if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    if {base_name(one) for one in method.decorator_list} & {"staticmethod", "classmethod"}:
        return None
    positional = [*method.args.posonlyargs, *method.args.args]
    return positional[0].arg if positional else None


def _binds(func: ast.AST, name: str) -> bool:
    """Whether *func* (a function nested in a method) binds *name* itself: a parameter, or a store in its own body."""
    args = func.args  # type: ignore[attr-defined]
    if name in {one.arg for one in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if one}:
        return True
    return any(
        isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store) for node in own_nodes(func)
    )


def _statement(node: ast.AST, parents: dict[int, ast.AST]) -> ast.stmt:
    """The statement holding *node* (itself, where it is one)."""
    while not isinstance(node, ast.stmt):
        node = parents[id(node)]
    return node


def _written(site: stores.StoreSite, form: str) -> str:
    """FieldChange.value of a store: the value stored as written, or the store as written (:data:`_WRITTEN_FORMS`)."""
    node = site.node
    if form == "unpacked":
        return ast.unparse(node)
    if form == "with":
        return "with " + ", ".join(ast.unparse(item) for item in node.items)  # type: ignore[attr-defined]
    if form == "for":
        target, iterable = node.target, node.iter  # type: ignore[attr-defined]
        head = "async for" if isinstance(node, ast.AsyncFor) or bool(getattr(node, "is_async", False)) else "for"
        return f"{head} {ast.unparse(target)} in {ast.unparse(iterable)}"
    return ast.unparse(site.value) if site.value is not None else ""


def _form(site: stores.StoreSite) -> str:
    """The store's form for :func:`_written`: an assignment's target that is not one of its targets itself is an
    unpacked part (``self.F, x = v``)."""
    if site.form != "assign":
        return site.form
    node = site.node
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]  # type: ignore[attr-defined]
    direct = any(isinstance(one, ast.Attribute) and one.value is site.receiver for one in targets)
    return "assign" if direct else "unpacked"


def _own_stores(methods: Sequence[tuple[str, ast.AST]], ids: dict[int, str], rel_path: str, field: str,
                open_stores: list[str]) -> list[FieldChange]:  # fmt: skip
    """Every store of the field on a method's own object (M2a step 7 batch 3, design_batch3 d3; R1460 / R1461), read by
    the shared store reader the Writes are made from (:func:`panda.stores.store_sites`) -- the home of fieldstate's
    old ``self.F = v`` recognizer, which took an assignment's target ``self.F`` (the literal name) in the method's own
    body only.  Every form the reader knows: an assignment (annotated with a value, augmented, an unpacked part), a
    ``for`` / ``with`` target, ``setattr`` / ``__setattr__`` / ``object.__setattr__`` / ``super().__setattr__`` /
    ``_orig_setattr`` by the constant name, ``__dict__["F"]``.  The receiver: the method's first parameter by any
    name, or ``super()`` (writes._on_self); in a function nested in the method, the same name where that function
    binds it not; a nested class runs elsewhere.  Against the old: it took the literal name ``self`` anywhere in the
    method's own body -- a staticmethod's parameter so named too -- and no nested function's store (0 either way on
    s / j).  Each a ``store`` change: its statement's line and arm conditions,
    the value as written (:func:`_written`).  A store by a name not read on the own object may set the field too:
    FieldState has no open flag, so each is listed in *open_stores* (``path:line``) for the build's log (R1461 4).  A
    store through an alias of the own object (``me = self; me.F = v``) is a change neither this nor the old took:
    the instance-stores census records each as an ``alias of <self>`` hit, so the stamp shows where to look (R1462;
    0 on s / j)."""
    found: list[FieldChange] = []
    for owner, method in methods:
        me = _self_name(method)
        if me is None:
            continue
        parents = {id(child): node for node in ast.walk(method) for child in ast.iter_child_nodes(node)}
        for site in stores.store_sites(method):
            if site.receiver is not None and not (isinstance(site.receiver, ast.Name) and site.receiver.id == me):
                continue
            # the functions between the store and the method: a class there runs elsewhere; a function binding the
            # name holds another object
            inner: Optional[ast.AST] = None
            up = parents.get(id(site.node))
            mine = True
            while up is not None and up is not method:
                held = isinstance(up, _SCOPES) and site.receiver is not None and _binds(up, me)
                if isinstance(up, ast.ClassDef) or held:
                    mine = False
                    break
                if inner is None and isinstance(up, _SCOPES):
                    inner = up
                up = parents.get(id(up))
            if not mine:
                continue
            statement = _statement(site.node, parents) if not isinstance(site.node, ast.stmt) else site.node
            if site.name is None:
                open_stores.append(f"{rel_path}:{statement.lineno}")
                continue
            if site.name != field:
                continue
            found.append(
                FieldChange(
                    owner=f"{rel_path}::{ids[id(inner)]}" if inner is not None and id(inner) in ids else owner,
                    line=statement.lineno,
                    how=CHANGE_STORE,
                    value=_written(site, _form(site)),
                    conditions=pathcond.arm_condition(statement),
                )
            )
    return found


def field_states(modules: list[SourceModule], owners: set[str]) -> list[FieldState]:
    """A :class:`FieldState` for each field of ``self``, or key of its entries, a test of a method of a class holding
    one of *owners* (``<file>::<id>``, as the reach graph names them) reads, with every change of it the class's
    methods make (:mod:`fieldstate`)."""
    found: list[FieldState] = []
    open_stores_all: set[str] = set()
    for module in modules:
        ids = def_ids(module.tree)
        for cls in ast.walk(module.tree):
            if not isinstance(cls, ast.ClassDef) or id(cls) not in ids:
                continue
            methods = [
                (f"{module.rel_path}::{ids[id(node)]}", node)
                for node in cls.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(node) in ids
            ]
            if not any(owner in owners for owner, _method in methods):
                continue
            tested: dict[tuple[str, str], list[str]] = {}
            open_stores: list[str] = []
            for owner, method in methods:
                for line, test in _tests(method):
                    for read in _reads(method, test):
                        tested.setdefault(read, []).append(f"{owner}:{line}")
            for (field, key), tests in sorted(tested.items()):
                found.append(
                    FieldState(
                        cls=f"{module.rel_path}::{ids[id(cls)]}",
                        field=field,
                        key=key,
                        tests=sorted(set(tests)),
                        changes=sorted(
                            [
                                *(one for owner, method in methods for one in _changes(owner, method, field, key)),
                                *(_own_stores(methods, ids, module.rel_path, field, open_stores) if not key else ()),
                            ],
                            key=lambda one: (one.line, one.owner),
                        ),
                    )
                )
            open_stores_all.update(open_stores)
    if open_stores_all:
        logger.info("fieldstate: stores by a name not read on the own object of a FieldState class (not listed as "
                    "changes; R1461 4): %s", sorted(open_stores_all))
    return found
