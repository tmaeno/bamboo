"""The bind reader's settle on Point (switch (2); design_switch2_parts.md, spec v0.43.4 588393e7): what an expression a
bind reader ends at holds, read by the evaluator -- ``evaluate(expr_of(node), env)`` -- in place of today's stand-in
(SqlStandIns.settle, values.handed over the resolver).

The Env (:class:`SettleEnv`) is 7.6a's for the function holding the expression (core.handed's HandedEnv, no route:
settle reads no caller, as today's stand-in), and, for an attribute or a free name, what :class:`Supplies` gives
under a premise a census checks (spec v0.43.3: the token names the premise and what the census cannot see):
- a declared constant (core.declared: one binding in its body; no other store by name; for a list, set or mapping,
  every load that may be it read-only by a whitelist, owner-aware: R354 / R360 / R364);
- a factory stamp (:class:`Stamps`: ``self.<attr>`` where every object of the method's class is one the factory made,
  today's factories rule, under a typed census, R355 B (i));
- a Mapping (C, spec v0.43.4): what a call landing on one method whose body returns a dict display of literals gives
  (a fresh dict each call; :meth:`Supplies.fresh`, handed to Point as Env.call by the call's spelling), a declared
  mapping (core.declared), and a local holding either where every read of the name in its function reads it without
  changing it or letting it out (the local census: core.declared's whitelist).
Where a supply gives several values -- a stamp read from two rows, a ``for`` target over a Mapping's ``.items()`` /
``.values()`` / ``.keys()`` -- settle answers their union, Point read once per member (D, the Set answer; one such
key in an expression, else nothing).  D reads every member: it does not narrow a ``for`` target by the tests on the
way to the read (today's mapping reader does, for a run-time key), so such a read answers a wider set -- never a
value the supply does not hold (named: the auditor's R364).

The answer is the reader's: the values, spelled as today spells them (a str as it is, anything else as Python spells
it); a list, tuple or frozenset of scalars, and a declared list's or set's Shape, read as its items (as today reads a
display or a list constant); nothing where Point gives no value.

:func:`bind_reader` lands the switch in the tree: panda.sqlruns' BindReader with this settle, over a view keyed by
the same supplies (:func:`keyed_view`) -- what the level 1 harness and any reader of statement runs build.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import Any, Callable, Mapping, Optional, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import types_mypy as TM
from bamboo.codemap.core import values
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.declared import (
    Declared,
    Forwarder,
    loads_read_only,
    mapping_of,
    stored_by_name,
)
from bamboo.codemap.core.evaluator import domains as D
from bamboo.codemap.core.evaluator.run import NOT_KNOWN, Env, EnvKey, Known, evaluate
from bamboo.codemap.core.flowview import FlowView, ViewError
from bamboo.codemap.core.handed import Handed, HandedEnv
from bamboo.codemap.core.keys import AttributeKey, Binding, DefKey, Module
from bamboo.codemap.panda.recognizers import factories

_SCALARS = (str, int, float, bool, type(None))
#: Callees panda knows to read their argument only, each with its premise (the auditor's R360 (i)): the IN-list
#: helper of pandacommon, whose reading is a premise about the version read.  By the module it is imported from and
#: its name, not the name alone (R364 2): a corpus test module defines a function of the same name.
IN_LIST_READERS = {
    ("pandacommon.pandautils.PandaUtils", "get_sql_IN_bind_variables"):
        "reads its argument only (pandacommon 0.1.11, read)",
}  # fmt: skip
#: How many members a several-valued supply is read for (D); past it, nothing.
MEMBERS_CAP = 16
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def declared_of(calls: Any) -> Declared:
    """The declared constants of *calls*' corpus, with panda's read-only callees handed to the census."""
    return Declared(calls, IN_LIST_READERS)


class Stamps:
    """The factory stamp (B): ``self.<attr>`` in a method of class C, for an attribute FactoryBase stamps on the
    plugins it makes (factories.stamps), keyed AttributeKey(C, attr).  Its values are today's (factories._stamped:
    the rows naming each class an object of C can be, every such class built through the factory only, no method
    but ``__init__`` setting it), kept only where the typed census finds no other store that may land on such an
    object: a store's receiver of a stamped class -- one of C's objects' classes or a base in their MROs -- or of no
    class mypy names breaks it; the factory's own stamp and a store in the ``__init__`` of a stamped class or base
    (it runs before the stamp) do not."""

    def __init__(self, calls: Any, declared: Declared) -> None:
        self.calls = calls
        self.declared = declared
        self.stamped: dict[str, str] = factories.stamps(calls)
        _made, choices = factories.plugin_factories(calls) if self.stamped else ([], [])
        self.rows: dict[str, list[Any]] = {}
        for choice in choices:
            self.rows.setdefault(choice.plugin, []).append(choice)
        self._owned: dict[AttributeKey, tuple[str, ast.ClassDef]] = {}
        self._members: dict[AttributeKey, Optional[list[str]]] = {}
        self._stores: Optional[dict[str, list[tuple[Module, ast.AST, ast.AST]]]] = None

    def key_of(self, module: Module, node: ast.AST) -> Optional[AttributeKey]:
        if not (isinstance(node, ast.Attribute) and node.attr in self.stamped and isinstance(node.value, ast.Name)):
            return None
        func = _enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if func is None or node.value.id != factories._self_name(func):
            return None
        owned = self.calls.types.method_class(module.path, func)
        record = self.calls.index.record_of(owned[1]) if owned is not None else None
        if owned is None or record is None:
            return None
        key = AttributeKey(record.key, node.attr)
        self._owned.setdefault(key, owned)
        return key

    def knows(self, key: AttributeKey) -> bool:
        return key in self._owned

    def members(self, key: AttributeKey) -> Optional[list[str]]:
        """The stamp's values for *key*, or None where today's rule or the typed census gives none."""
        if key not in self._members:
            owned = self._owned[key]
            found = factories._stamped(self.calls, owned, key.name, self.stamped[key.name], self.rows)
            self._members[key] = found if found and self._unbroken(owned, key.name) else None
        return self._members[key]

    def token(self) -> str:
        census = self.declared.census()
        unseen = ", ".join(f"{kind} {count}" for kind, count in sorted(census.unseen.items()))
        # The stores walk the census's trees, so the census's boundary is this token's too (R436 1).
        return (
            f"stamped (typed census: no other store on a stamped object; ASSUMED: {unseen or 'none'}; "
            f"{census.boundary()})"
        )

    def _unbroken(self, owned: tuple[str, ast.ClassDef], attribute: str) -> bool:
        classes = {(where, cls.name) for where, cls in self.calls.objects_of(owned)}
        bases = {(where, cls.name) for one in self.calls.objects_of(owned) for where, cls in self.calls.types.mro(*one)}
        stamped = classes | bases
        walked = {module for module, _tree in self.declared.census().walked}
        for module, node, receiver in self.stores().get(attribute, ()):
            if module in walked:
                return False  # a walked-past file has no mypy types: its receiver's classes are not known (R438 2)
            func = _enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if module.path == factories.FACTORY[0] and func is not None and func.name == "_stamp":
                continue  # the factory's own stamp
            if func is not None and func.name == "__init__":
                holder = _enclosing(node, (ast.ClassDef,))
                if holder is not None and (module.path, holder.name) in stamped:
                    continue  # runs before the stamp
            found = self.calls.typed.receiver_classes(span_of(module, receiver))
            if isinstance(found, TM.Unknown):
                return False
            for one in found:
                cls = one.cls if isinstance(one, TM.ClassObject) else one
                if isinstance(cls, DefKey) and (cls.module.path, cls.qualname) in stamped:
                    return False
        return True

    def stores(self) -> dict[str, list[tuple[Module, ast.AST, ast.AST]]]:
        """Every store to an attribute of a stamped name: (module, the storing node, its receiver) -- in the build's
        index and in the pin's files the corpus walks past (the census's ``walked``, R438 2)."""
        if self._stores is None:
            self._stores = {}
            census = self.declared.census()
            forwards = census.forwards
            for module, tree in [*self.calls.index.trees.items(), *census.walked]:
                for node in ast.walk(tree):
                    for receiver, attribute in _stamped_stores(node, self.stamped, forwards):
                        self._stores.setdefault(attribute, []).append((module, node, receiver))
        return self._stores


class Supplies:
    """What the settle Env supplies under a premise, and FlowView's ``attribute_keys`` hand-in naming its keys."""

    def __init__(self, calls: Any) -> None:
        self.calls = calls
        self.declared = declared_of(calls)
        self.stamps = Stamps(calls, self.declared)
        self._fresh: dict[int, Optional[tuple[D.Mapping, str]]] = {}
        self._locals: dict[Binding, object] = {}
        self._loops: dict[Binding, Optional[tuple[list[object], str]]] = {}

    def key_of(self, module: Module, node: ast.AST) -> Optional[AttributeKey]:
        return self.stamps.key_of(module, node) or self.declared.key_of(module, node)

    def members(self, key: AttributeKey) -> Optional[tuple[list[object], object]]:
        """The values a key may hold and the token they carry; None where nothing is supplied."""
        if self.stamps.knows(key):
            found = self.stamps.members(key)
            return (list(found), self.stamps.token()) if found else None
        held = self.declared.value(key)
        return ([held.value], held.token) if isinstance(held, Known) else None

    # --- C: mappings (spec v0.43.4) ---------------------------------------------------------------------------------

    def fresh(self, file: str, func: ast.AST, call: ast.Call) -> Optional[tuple[D.Mapping, str]]:
        """What *call*, made in *func* of *file*, returns where the corpus places it on one method whose body is a
        ``return`` of a dict display of literals and nothing else -- a fresh dict each call -- with its token; None
        elsewhere (a decorator but classmethod / staticmethod, a docstring aside any other statement, a name or a
        module dict returned)."""
        if not isinstance(call.func, (ast.Name, ast.Attribute)):
            return None
        placed = self.calls.callees(file, func, call)
        if len(placed.targets) != 1 or placed.unplaced or placed.thread:
            return None
        target = placed.targets[0].func
        if id(target) not in self._fresh:
            found = _fresh_display(target)
            premise = f"fresh dict ({getattr(target, 'name', '?')} returns a dict display of literals each call)"
            self._fresh[id(target)] = (found, premise) if found is not None else None
        return self._fresh[id(target)]

    def called_in(self, file: str, func: Optional[ast.AST], node: ast.expr) -> dict[str, Callable[..., Any]]:
        """The settle Env's calls for *node*: *node* itself and each call a subscript in it reads (``f()[k]``) where
        :meth:`fresh` gives its Mapping, by spelling -- Point asks Env.call by spelling, so a spelling met twice
        landing on two mappings is neither's."""
        if func is None:
            return {}
        file = self.calls.types.file_of(func) or file
        calls = [node] if isinstance(node, ast.Call) else []
        calls += [
            one.value for one in ast.walk(node) if isinstance(one, ast.Subscript) and isinstance(one.value, ast.Call)
        ]
        found: dict[str, Optional[D.Mapping]] = {}
        for call in calls:
            assert isinstance(call, ast.Call)
            held = self.fresh(file, func, call)
            name = ast.unparse(call.func)
            mapping = held[0] if held is not None else None
            if name not in found:
                found[name] = mapping
            elif found[name] is None or mapping is None or not D.same(found[name], mapping):
                found[name] = None
        return {name: _returning(mapping) for name, mapping in found.items() if mapping is not None}

    def local(self, view: FlowView, binding: Binding) -> object:
        """A local's value where it is a Mapping: ``m = <a call fresh gives, or a declared mapping>`` (one plain
        target) in a function whose every read of the name reads it without changing it or letting it out
        (:func:`_read_only`); a ``for`` target over a Mapping with one member (:meth:`loop_members`).  Known with
        its token, else NOT_KNOWN."""
        if binding in self._locals:
            return self._locals[binding]
        self._locals[binding] = NOT_KNOWN  # a name read again while its own value is read is not known
        found: object = NOT_KNOWN
        try:
            stmt = view._binder(binding.stmt)
        except ViewError:
            stmt = None
        func = _enclosing(stmt, _FUNCS) if stmt is not None else None
        if (
            isinstance(stmt, ast.Assign)
            and func is not None
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == binding.name
            and isinstance(stmt.value, (ast.Call, ast.Name, ast.Attribute))
        ):
            got, token = self._mapping_at(view, binding.stmt.module.path, func, stmt.value)
            if isinstance(got, D.Mapping) and self._read_only(func, binding.name, [got]):
                found = Known(got, f"local, every read read-only in {func.name}; {token}")
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            held = self.loop_members(view, binding)
            if held is not None and len(held[0]) == 1:
                found = Known(held[0][0], held[1])
        self._locals[binding] = found
        return found

    def loop_members(self, view: FlowView, binding: Binding) -> Optional[tuple[list[object], str]]:
        """The values a ``for`` target takes over a supplied Mapping's ``.items()`` (its key or value half),
        ``.values()`` or ``.keys()`` -- D's members -- with the token; None elsewhere, and where a member may be
        changed through the target (:func:`_read_only`)."""
        if binding in self._loops:
            return self._loops[binding]
        self._loops[binding] = None
        try:
            stmt = view._binder(binding.stmt)
        except ViewError:
            return None
        func = _enclosing(stmt, _FUNCS)
        if not isinstance(stmt, (ast.For, ast.AsyncFor)) or func is None:
            return None
        call = stmt.iter
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr in ("items", "values", "keys")
            and not call.args
            and not call.keywords
        ):
            return None
        half = _half(stmt.target, binding.name, call.func.attr)
        if half is None:
            return None
        got, token = self._mapping_at(view, binding.stmt.module.path, func, call.func.value)
        if not isinstance(got, D.Mapping):
            return None
        members: list[object] = []
        for one in got.keys() if half == "keys" else got.values():
            if not any(D.same(one, other) for other in members):
                members.append(one)
        if not self._read_only(func, binding.name, members):
            return None
        self._loops[binding] = (members, f"a member of {call.func.attr}() of {token}")
        return self._loops[binding]

    def _read_only(self, func: ast.AST, name: str, found: Sequence[object]) -> bool:
        """The local census (C): every load of *name* in *func* (nested scopes too, any binding of the name) read-only
        by core.declared's whitelist, asking the declared constants' reader calls and known operands."""
        return loads_read_only(func, name, found, self.declared)

    def _mapping_at(self, view: FlowView, file: str, func: ast.AST, node: ast.expr) -> tuple[object, str]:
        """What Point reads *node* to, in an Env knowing only the supplies (no binding but a local this gives)."""
        env = SettleEnv(Env(), self, None, self.called_in(file, func, node), view)
        verdict = evaluate(view.expr_of(view._span(node)), env)
        tokens = [str(one.token) for reason in verdict.why for one in reason.used if one.token is not None]
        if isinstance(node, ast.Call):
            held = self.fresh(file, func, node)
            tokens += [held[1]] if held is not None else []
        return verdict.value, "; ".join(tokens) or "supplied"


class SettleEnv(Env):
    """The settle Env: a binding as 7.6a's HandedEnv gives it, else a local Mapping the supplies give (C); an
    attribute by what declares it, one value as the supplies give it under their premises -- a several-valued key
    (an attribute, a ``for`` target) only as *chosen* (one member, D); NOT_KNOWN for any other key (spec v0.43.3).
    Its calls are *called* (a fresh dict's method, by spelling: C), then the inner Env's."""

    def __init__(
        self,
        inner: Env,
        supplies: Optional[Supplies],
        chosen: Optional[dict] = None,
        called: Optional[dict[str, Callable[..., Any]]] = None,
        view: Optional[FlowView] = None,
    ) -> None:
        self.inner = inner
        self.supplies = supplies
        self.chosen = chosen or {}
        self.called = called or {}
        self.view = view

    def value(self, key: EnvKey) -> object:
        if key in self.chosen:
            return self.chosen[key]
        if isinstance(key, AttributeKey):
            held = self.supplies.members(key) if self.supplies is not None else None
            if held is None or len(held[0]) != 1:
                return NOT_KNOWN
            return Known(held[0][0], held[1])
        if isinstance(key, Binding):
            found = self.inner.value(key)
            if found is NOT_KNOWN and self.supplies is not None and self.view is not None:
                return self.supplies.local(self.view, key)
            return found
        return NOT_KNOWN

    def reaching(self, name: E.Name) -> Optional[Sequence[Binding]]:
        return self.inner.reaching(name)

    def call(self, name: str) -> Optional[Callable[..., Any]]:
        found = self.called.get(name)
        return found if found is not None else self.inner.call(name)


def spelled(value: object) -> Optional[list[str]]:
    """A Point value as the reader's values, today's spelling; None where it gives none."""
    if isinstance(value, _SCALARS):
        return [value if isinstance(value, str) else repr(value)]
    # a display Point reads in place keeps its own kind -- a list display is a list (7.6a's (vii)) -- a declared
    # tuple is a tuple, a declared list or set its Shape with the items carried: the reader takes the items, as today
    # reads a display or a list constant
    if isinstance(value, D.Shape) and value.items is not None:
        value = value.items
    if isinstance(value, (tuple, list, frozenset)) and all(isinstance(one, _SCALARS) for one in value):
        items = sorted(value, key=repr) if isinstance(value, frozenset) else list(value)
        return [one if isinstance(one, str) else repr(one) for one in items]
    return None


def point_settle(
    view: FlowView, handed: Optional[Handed], supplies: Optional[Supplies]
) -> Callable[[ast.expr, ast.AST], list[values.Handed]]:
    """The bind reader's settle (BindReader's *settle*): ``(expression, the function holding it) -> [values.Handed]``,
    read by Point with :class:`SettleEnv`; ``[]`` where Point gives no value.  A several-valued supply (one per
    expression, at most MEMBERS_CAP members) is read once per member and the values joined (D)."""

    def settle(node: ast.expr, func: ast.AST) -> list[values.Handed]:
        span = view._span(node)
        try:
            def_ = view.function_of(view.statement_of(span))
        except Exception:  # noqa: BLE001 -- a module-level expression: no function, no binding known
            def_ = None
        inner: Env = HandedEnv(handed, def_, ()) if handed is not None and def_ is not None else Env()
        x = view.expr_of(span)
        holder = func if func is not None else _enclosing(node, _FUNCS)  # the reader's, else the def holding it
        called = supplies.called_in(span.module.path, holder, node) if supplies is not None else {}
        several: list[tuple[EnvKey, tuple[list[object], object]]] = []
        if supplies is not None:
            for key in _keys_read(x):
                held = supplies.members(key) if isinstance(key, AttributeKey) else supplies.loop_members(view, key)
                if held is not None and len(held[0]) > 1:
                    several.append((key, held))
        if not several:
            return _answer(evaluate(x, SettleEnv(inner, supplies, None, called, view)).value)
        if len(several) > 1 or len(several[0][1][0]) > MEMBERS_CAP:
            return []
        key, (members, token) = several[0]
        found: list[values.Handed] = []
        for member in members:
            chosen = {key: Known(member, token)}
            got = _answer(evaluate(x, SettleEnv(inner, supplies, chosen, called, view)).value)
            if not got:
                return []  # a member Point reads to nothing: not every value
            found.extend(one for one in got if one not in found)
        return found

    return settle


def _answer(value: object) -> list[values.Handed]:
    if value is D.UNKNOWN or isinstance(value, D._Unknown):
        return []
    found = spelled(value)
    return [values.Handed(one) for one in found] if found else []


def _keys_read(x: object) -> list[EnvKey]:
    """The keys an expression reads that a supply may give several values for: keyed attributes, binding-less names'
    refs, and the one binding a name reads where one reaches it (a ``for`` target), once each."""
    found: list[EnvKey] = []
    stack: list[object] = [x]
    while stack:
        one = stack.pop()
        if isinstance(one, E.Attribute) and one.key is not None and one.key not in found:
            found.append(one.key)
        if isinstance(one, E.Name) and not one.bindings and isinstance(one.ref, AttributeKey) and one.ref not in found:
            found.append(one.ref)
        if isinstance(one, E.Name) and len(one.bindings) == 1 and one.bindings[0] not in found:
            found.append(one.bindings[0])
        if dataclasses.is_dataclass(one) and not isinstance(one, type):
            for field in dataclasses.fields(one):
                held = getattr(one, field.name)
                stack.extend(held if isinstance(held, tuple) else [held])
    return found


def _returning(mapping: D.Mapping) -> Callable[..., Any]:
    return lambda *args, **kwargs: mapping


def _fresh_display(func: ast.AST) -> Optional[D.Mapping]:
    """*func*'s Mapping where its body (a docstring aside) is one ``return`` of a dict display of literals, and it is
    plain or a classmethod / staticmethod -- a fresh dict each call; None for anything else."""
    if not isinstance(func, ast.FunctionDef):
        return None
    plain = ("classmethod", "staticmethod")
    if any(not (isinstance(one, ast.Name) and one.id in plain) for one in func.decorator_list):
        return None
    body = func.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Dict):
        return None
    return mapping_of(body[0].value)


def _half(target: ast.expr, name: str, attr: str) -> Optional[str]:
    """Which half of a Mapping's pairs the ``for`` *target* binds *name* to: ``keys`` or ``values``; None for another
    shape (a bare name over ``.items()``: a pair)."""
    if attr in ("values", "keys"):
        return attr if isinstance(target, ast.Name) and target.id == name else None
    if isinstance(target, ast.Tuple) and len(target.elts) == 2:
        for index, one in enumerate(target.elts):
            if isinstance(one, ast.Name) and one.id == name:
                return "keys" if index == 0 else "values"
    return None


def _enclosing(node: ast.AST, kinds: tuple[type, ...]) -> Optional[Any]:
    current = getattr(node, "parent", None)
    while current is not None and not isinstance(current, kinds):
        current = getattr(current, "parent", None)
    return current


def _stamped_stores(
    node: ast.AST, stamped: dict[str, str], forwards: Optional[Mapping[str, Forwarder]] = None
) -> list[tuple[ast.AST, str]]:
    """The (receiver, attribute) pairs *node* stores to a stamped name: any target form, augmented, ``del``,
    ``setattr`` / ``delattr``, ``__setattr__`` / ``__delattr__`` (bound or through a class) or a call of one of
    *forwards* with the literal name (core.declared's :func:`~bamboo.codemap.core.declared.stored_by_name`, R430 4).
    A forwarder's call whose receiver is not placed (not a bound call) counts with the call itself as its receiver,
    whose classes are not known, so the stamp is refused.  A computed name is no store here: the declared census
    names it ASSUMED in the token."""
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor)):
        targets = [node.target]
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        targets = [item.optional_vars for item in node.items if item.optional_vars is not None]
    elif isinstance(node, ast.Delete):
        targets = list(node.targets)
    found: list[tuple[ast.AST, str]] = []
    while targets:
        one = targets.pop()
        if isinstance(one, (ast.Tuple, ast.List)):
            targets.extend(one.elts)
        elif isinstance(one, ast.Starred):
            targets.append(one.value)
        elif isinstance(one, ast.Attribute) and one.attr in stamped:
            found.append((one.value, one.attr))
    placed = stored_by_name(node, forwards) if isinstance(node, ast.Call) else None
    if placed is not None and isinstance(placed.name, ast.Constant) and placed.name.value in stamped:
        receiver = placed.receiver if placed.receiver is not None or placed.kind != "forwarder" else node
        if receiver is not None:
            found.append((receiver, placed.name.value))
    return found


def keyed_view(index: Any, supplies: Supplies, **kwargs: Any) -> FlowView:
    """A FlowView over *index* whose Expr carries the keys *supplies* names (its ``attribute_keys``): the view the
    settle reads on.  *kwargs*: FlowView's other hand-ins."""
    return FlowView(index, attribute_keys=supplies.key_of, **kwargs)


def bind_reader(
    view: FlowView,
    supplies: Supplies,
    callers: Callable[[DefKey], Any],
    in_lists: Callable[[Any], Any],
    handed: Optional[Handed] = None,
    element: Optional[Callable[..., Any]] = None,
    callees: Optional[Callable[..., Any]] = None,
) -> Any:
    """panda.sqlruns' BindReader with the switch's settle (switch (2)): :func:`point_settle` over *view*, which must
    be keyed by *supplies* (:func:`keyed_view`) -- a view built without them would read every attribute unkeyed."""
    from bamboo.codemap.panda.sqlruns import BindReader

    if view.attribute_keys != supplies.key_of:
        raise ValueError("bind_reader: the view is not keyed by these supplies (build it with keyed_view)")
    return BindReader(view, point_settle(view, handed, supplies), callers, in_lists, handed, element, callees)
