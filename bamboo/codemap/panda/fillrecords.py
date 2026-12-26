"""The fill record (E6, spec 11.1; M2b step 9, design_e6 d2, the auditor's R1500 / R1508 / R1509, the querier's
e7445722).

A spec object filled from a fetched row -- ``job = JobSpec(); job.pack(res[0])`` after ``res = self.cur.fetchall()``
(peekJob, the querier's F44) -- or a tuple of attributes assigned a fetched row (``job.jobsetID, = cur.fetchone()``).
Where the row comes from is read with fills' own origin reader (:class:`fills._Reader`): the fetch, and the run whose
region or tail holds it, as a reader of the value reads it at query time.  One record per fill:

- ``site``: the pack call (a SiteKey, call), or the tuple assignment (its StmtKey);
- ``object``: the name as written; ``class``: the corpus class -- the constructor at the object's binding
  (``job = JobSpec()``), else the declared type where it is exactly one corpus class; null otherwise, and for a
  tuple fill, whose attributes' keys name their classes;
- ``pick``: ``one`` (fetchone's row), ``at`` with ``index`` (an element of the rows at a constant index: fetchall's
  ``res[0]``), ``each`` (a for target over the rows), else ``open``;
- ``read``: the run's call (its SiteKey) where every text it runs is read and is a SELECT (:func:`selects`); null
  otherwise, which fails closed;
- ``attributes``: ``all`` where the pack pairs each name of the class's attribute list -- the class constant it
  iterates, ``_attributes`` (JobSpec) or ``attributes`` (JediTaskSpec) -- with the row's element at that name's
  index (the pack is read by its shape, a positive list: :func:`_pack_shape`), and every Statement the build
  rendered at that read lists that attribute list in its select, in order, case-insensitive -- so each attribute
  takes the column of its own name; a tuple fill's own attributes; else ``open``.  The list is read off the class, so
  "all" also needs the pack's read of it to give it (R1511 - R1513): no class of the chain has code the builder does
  not read (a decorator, a metaclass, a base outside the corpus) or a __getattribute__ but JobSpec's shape
  (:func:`_getattribute_kept`), and the instance-stores census shows no store of the list's name on an object of
  the chain (:func:`_shadowed`) -- which rests on its premise, instance-stores-seen;
- ``store``: ``raw`` where the value reaches the instance as fetched; else ``open`` (R1500 1c as R1508 and R1509
  corrected it): the pack hands the row's element unchanged to ``object.__setattr__`` -- which no class's own
  __setattr__ intercepts -- and no class of the runtime class's MRO may run code of its own on the store
  (:func:`_data_descriptor`, a positive list); a tuple fill is a plain store, so a __setattr__ defined in the chain
  opens it too.  The runtime class is the class where the constructor binds it, else the class or any corpus
  subclass of it (R1508 1): every such MRO is read, and their packs must read one attribute list;
- ``premises``: the keys those values rest on (R1512), in the fields' order, once each, as (key, verdict) pairs
  (R1524, as LogFiles.premises): instance-stores-seen where attributes are "all", with the verdict the stamp's
  instance-stores census gives; subclasses-in-corpus where the store is "raw" for a class read by its declared type
  (every corpus subclass's MRO read), assumed (a view-only key); none for a value "open" (:func:`verdict_in`).

What a read of the stored value gives (JobSpec.__getattribute__) is not the fill's: ORIGIN's and the print's (R1508 5);
nor is a list element picked from a callee's result (Watcher's ``peekJobs(...)[0]``: ORIGIN's, PY-CONT).
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Union

from bamboo.codemap.core import callfacts, declared, instancestores, pathcond
from bamboo.codemap.core import census as core_census
from bamboo.codemap.core import keys as core_keys
from bamboo.codemap.core.census import INSTANCE_STORES_SEEN
from bamboo.codemap.core.classes import SUBCLASSES_IN_CORPUS
from bamboo.codemap.core.keys import AttributeKey, SiteKey, Span
from bamboo.codemap.panda import fills, heldfrom, sql
from bamboo.codemap.panda.sqlruns import StatementRun
from bamboo.codemap.sql import text as sqltext
from bamboo.codemap.sql.statement import Statement

PICKS = (fills.PICK_ONE, fills.PICK_AT, fills.PICK_EACH, "open")
ALL, OPEN, RAW = "all", "open", "raw"
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: Decorators whose result defines no __set__: a store of the name on an instance does not pass through them.
_NO_SET = ("classmethod", "staticmethod")
#: The stores a pack's shape takes (:func:`_pack_shape`): the first passes no class's own __setattr__, the second
#: runs it.
_RAW_STORE = "object.__setattr__"
_STORES = (_RAW_STORE, "setattr")
#: What a name in a pack's loop holds (:func:`_pack_shape`): the attribute list's item, the row's element, the index.
_ITEM, _VALUE, _INDEX = "item", "value", "index"
#: The instance-stores census's forms a class mark of the chain may carry with the attribute list unshadowed (R1513):
#: a class whose plain stores or deletes run its code (each such store is its own hit), one defining __getattr__
#: (it does not run for a name the class holds), one defining __getattribute__ (read by its shape,
#: :func:`_getattribute_kept`).
_MARKS_KEPT = ("defined __setattr__", "defined __delattr__", "defined __getattr__", "defined __getattribute__")
#: The census's forms of a store by a computed name whose name the builder reads (:func:`_names_at`).
_NAMES_READ = ("builtin", "dunder")


@dataclass(frozen=True)
class Fill:
    """One fill (the module docstring)."""

    site: Union[SiteKey, Span]
    object: str
    cls: Optional[str]
    pick: str
    index: Optional[int]
    read: Optional[SiteKey]
    attributes: Union[str, tuple[AttributeKey, ...]]
    store: str
    premises: tuple[tuple[str, str], ...] = ()


def fill_json(fill: Fill, table: Optional[Any] = None) -> dict[str, Any]:
    """*fill* as the dump writes it."""
    out: dict[str, Any] = {
        "site": core_keys.to_json(fill.site, table),
        "object": fill.object,
        "class": fill.cls,
        "pick": fill.pick,
        "read": core_keys.to_json(fill.read, table) if fill.read is not None else None,
        "attributes": fill.attributes if isinstance(fill.attributes, str)
        else [core_keys.to_json(one, table) for one in fill.attributes],
        "store": fill.store,
        "premises": [list(one) for one in fill.premises],
    }  # fmt: skip
    if fill.index is not None:
        out["index"] = fill.index
    return out


def fill_from_json(value: Any, table: Optional[Any] = None) -> Fill:
    """A dump's fill, read back."""
    site_kind = "SiteKey" if "span" in value["site"] else "Span"
    attributes = value["attributes"]
    return Fill(
        site=core_keys.from_json(value["site"], site_kind, table),  # type: ignore[arg-type]
        object=str(value["object"]),
        cls=value.get("class"),
        pick=str(value["pick"]),
        index=value.get("index"),
        read=(core_keys.from_json(value["read"], "SiteKey", table)  # type: ignore[arg-type]
              if value.get("read") else None),
        attributes=attributes if isinstance(attributes, str)
        else tuple(core_keys.from_json(one, "AttributeKey", table) for one in attributes),  # type: ignore[misc]
        store=str(value["store"]),
        premises=tuple((str(key), str(verdict)) for key, verdict in value.get("premises", ())),
    )  # fmt: skip


@dataclass
class Counts:
    """What the build logs: the fills by each field's value, how each class was found (R1508 1), and the fills with
    no read (R1508 2)."""

    fills: int = 0
    picks: Counter = field(default_factory=Counter)
    attributes: Counter = field(default_factory=Counter)
    stores: Counter = field(default_factory=Counter)
    classes: Counter = field(default_factory=Counter)
    read_null: list[str] = field(default_factory=list)


def _class_of(calls: Any, file: str, func: ast.AST, name: ast.Name, before: int) -> tuple[Any, str]:
    """``((file, ClassDef) | None, how)``: the constructor at *name*'s last binding before *before* in *func*
    (``constructor``), else the declared type of the name there when it is one corpus class (``declared``)."""
    bound = [node for node in ast.walk(func) if isinstance(node, ast.Assign) and node.lineno < before
             and any(isinstance(t, ast.Name) and t.id == name.id for t in node.targets)]  # fmt: skip
    if bound:
        value = max(bound, key=lambda node: node.lineno).value
        if isinstance(value, ast.Call):
            found = calls.types.of_expression(file, func, value)
            spelled = value.func.id if isinstance(value.func, ast.Name) else getattr(value.func, "attr", None)
            if found is not None and found[1].name == spelled:
                return found, "constructor"
    found = calls.types.of_expression(file, func, name)
    return (found, "declared") if found is not None else (None, "none")


def _chains(calls: Any, found: Any, how: str) -> list[list[tuple[str, ast.ClassDef]]]:
    """The MROs a runtime object of *found* may have: its own where the constructor binds it, else its own and every
    corpus subclass's (R1508 1)."""
    file, cls = found
    classes = [(file, cls)]
    if how != "constructor":
        seen = {(file, cls.lineno)}
        stack = [(file, cls)]
        while stack:
            for one in calls.subclasses(*stack.pop()):
                if (one[0], one[1].lineno) not in seen:
                    seen.add((one[0], one[1].lineno))
                    classes.append(one)
                    stack.append(one)
    return [calls.types.mro(*one) for one in classes]


def _bound_once(chain: list[tuple[str, ast.ClassDef]], name: str) -> Optional[ast.AST]:
    """What binds *name* in the first class of *chain* whose own body binds it (:func:`heldfrom._class_binds`), where
    that body binds it once: the def, class or import, or the class body's assignment of the name alone; None where no
    class binds it, the first binds it twice or more, or once some other way (a loop's target, an annotated or chained
    assignment, a statement nested in another)."""
    for _file, cls in chain:
        binds = heldfrom._class_binds(cls, name)
        if binds:
            if len(binds) != 1:
                return None
            if isinstance(binds[0], ast.Name):
                return next((stmt for stmt in cls.body if isinstance(stmt, ast.Assign) and stmt.targets == binds), None)
            return binds[0]
    return None


def _class_constant(chain: list[tuple[str, ast.ClassDef]], name: str) -> Optional[list[str]]:
    """The class constant *name* as the MRO finds it: bound once, by an assignment of the name alone to a literal
    tuple or list of strings; None otherwise."""
    bound = _bound_once(chain, name)
    if not isinstance(bound, ast.Assign):
        return None
    try:
        value = ast.literal_eval(bound.value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    ok = isinstance(value, (tuple, list)) and all(isinstance(one, str) for one in value)
    return [str(one) for one in value] if ok else None


def _pack_of(chain: list[tuple[str, ast.ClassDef]]) -> Optional[tuple[str, str]]:
    """``(list, store)``: the pack the MRO finds -- bound once, by an undecorated def -- read by its shape
    (:func:`_pack_shape`); None otherwise."""
    pack = _bound_once(chain, "pack")
    return _pack_shape(pack) if isinstance(pack, ast.FunctionDef) and not pack.decorator_list else None


def _pack_shape(pack: ast.FunctionDef) -> Optional[tuple[str, str]]:
    """``(list, store)`` where *pack* -- ``(self, row)`` -- is one ``for`` over the class constant ``self.<list>``
    whose last statement is ``<store>(self, name, value)``, *store* one of :data:`_STORES`, *name* the list's item and
    *value* the row's element at the same index, unchanged.  The loop's own target gives them (``for i in
    range(len(self.L))``, ``for i, attr in enumerate(self.L)``, ``for attr, val in zip(self.L, row)``), a plain name
    the loop's body assigned one before, or the subscript itself (``self.L[i]``, ``row[i]``).  None for any other
    body (a positive list, R1509): a converted value, another index, another statement, another store."""
    args = pack.args
    if args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults or len(args.args) != 2:
        return None
    me, row = args.args[0].arg, args.args[1].arg
    body = pack.body[1:] if ast.get_docstring(pack) is not None else pack.body
    if len(body) != 1 or not isinstance(body[0], ast.For) or body[0].orelse:
        return None
    loop = body[0]

    def own(node: ast.expr) -> Optional[str]:
        return node.attr if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (
            node.value.id == me) else None  # fmt: skip

    def called(node: ast.expr, name: str, count: int) -> list[ast.expr]:
        return node.args if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name \
            and len(node.args) == count and not node.keywords else []  # fmt: skip

    target = loop.target
    names = [one.id for one in target.elts if isinstance(one, ast.Name)] if isinstance(target, ast.Tuple) else (
        [target.id] if isinstance(target, ast.Name) else [])  # fmt: skip
    if isinstance(target, ast.Tuple) and len(names) != len(target.elts):
        return None
    listed: Optional[str] = None
    held: dict[str, str] = {}
    if (ranged := called(loop.iter, "range", 1)) and (counted := called(ranged[0], "len", 1)) and len(names) == 1:
        listed, held = own(counted[0]), {names[0]: _INDEX}
    elif (counted := called(loop.iter, "enumerate", 1)) and len(names) == 2:
        listed, held = own(counted[0]), {names[0]: _INDEX, names[1]: _ITEM}
    elif (zipped := called(loop.iter, "zip", 2)) and len(names) == 2 and isinstance(zipped[1], ast.Name) and (
            zipped[1].id == row):  # fmt: skip
        listed, held = own(zipped[0]), {names[0]: _ITEM, names[1]: _VALUE}
    if listed is None or len(set(names)) != len(names) or {me, row} & set(names):
        return None

    def meaning(node: ast.expr) -> Optional[str]:
        if isinstance(node, ast.Name):
            return held.get(node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Name) and held.get(node.slice.id) == _INDEX:
            if own(node.value) == listed:
                return _ITEM
            if isinstance(node.value, ast.Name) and node.value.id == row:
                return _VALUE
        return None

    for stmt in loop.body[:-1]:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            return None
        name, means = stmt.targets[0].id, meaning(stmt.value)
        if means is None or name in held or name in (me, row):
            return None
        held[name] = means
    last = loop.body[-1]
    call = last.value if isinstance(last, ast.Expr) else None
    if not (isinstance(call, ast.Call) and ast.unparse(call.func) in _STORES and len(call.args) == 3
            and not call.keywords):  # fmt: skip
        return None
    first, name_arg, value_arg = call.args
    if not (isinstance(first, ast.Name) and first.id == me and meaning(name_arg) == _ITEM
            and meaning(value_arg) == _VALUE):  # fmt: skip
        return None
    return listed, ast.unparse(call.func)


def _literal(node: Optional[ast.expr]) -> bool:
    """A literal constant: a str, int, float, bool or None, or a tuple of those."""
    if isinstance(node, ast.Constant):
        return node.value is None or isinstance(node.value, (str, int, float, bool))
    return isinstance(node, ast.Tuple) and all(_literal(one) for one in node.elts)


def _data_descriptor(types: Any, chain: list[tuple[str, ast.ClassDef]], names: Optional[set[str]]) -> bool:
    """Whether a store of a filled attribute (*names*, lowered; None: not known) may run through code other than the
    instance's own storage, by a positive list (R1509): every class of *chain* is made by no decorator and no
    metaclass; every base clause names ``object`` or a corpus class (a base outside the corpus has descriptors no
    one read); no def of a filled name is decorated by anything but ``classmethod`` / ``staticmethod`` (which define
    no ``__set__``: JediTaskSpec's ``columnNames``); and every class attribute of a filled name is a literal constant
    (a str, int, float, bool or None, or a tuple of those) -- ``x = Field()``, ``x = _field``, ``x = mod.FIELD`` or a
    lambda may be a descriptor.  Where the names are not known, every non-dunder class attribute must be a literal.
    ``__slots__`` does not open it: a slot's member descriptor stores the value it is given unchanged (JobSpec's
    ``__slots__ = _attributes + (...)``)."""
    if _unread_class(types, chain):
        return True
    for _file, cls in chain:
        for stmt in cls.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.decorator_list and (
                names is None or stmt.name.lower() in names
            ) and not all(ast.unparse(one) in _NO_SET for one in stmt.decorator_list):  # fmt: skip
                return True
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(
                stmt, ast.AnnAssign) else []  # fmt: skip
            value = getattr(stmt, "value", None)
            for target in targets:
                if not isinstance(target, ast.Name) or (target.id.startswith("__") and target.id.endswith("__")):
                    continue
                if (names is None or target.id.lower() in names) and value is not None and not _literal(value):
                    return True
    return False


def _unread_class(types: Any, chain: list[tuple[str, ast.ClassDef]]) -> bool:
    """Whether a class of *chain* has code the builder does not read: one made by a decorator or a metaclass, or a
    base clause naming neither ``object`` nor a corpus class (R1509 (b))."""
    for file, cls in chain:
        if cls.decorator_list or any(keyword.arg == "metaclass" for keyword in cls.keywords):
            return True
        for base in types.run_bases(file, cls):
            if ast.unparse(base) != "object" and types.class_named(file, pathcond.unsubscripted(base)) is None:
                return True
    return False


def _getattribute_kept(chain: list[tuple[str, ast.ClassDef]]) -> bool:
    """Whether a read of a class constant on an instance gives the constant (R1513 4): no class of *chain* binds
    ``__getattribute__``, or the one binding it does so once, by an undecorated def of ``(self, name)`` that returns
    ``object.__getattribute__(self, name)`` unchanged, or a constant only where that is None (JobSpec's)::

        ret = object.__getattribute__(self, name)
        if ret is None:
            return "NULL"
        return ret

    A constant the builder reads is never None, so the read gives it.  ``__getattr__`` does not run for a name the
    class holds."""
    for _file, cls in chain:
        binds = heldfrom._class_binds(cls, "__getattribute__")
        if not binds:
            continue
        func = binds[0]
        if len(binds) != 1 or not isinstance(func, ast.FunctionDef) or func.decorator_list:
            return False
        args = func.args
        if args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults or len(args.args) != 2:
            return False
        me, name = args.args[0].arg, args.args[1].arg
        read = f"object.__getattribute__({me}, {name})"
        body = func.body[1:] if ast.get_docstring(func) is not None else func.body
        if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None and (
                ast.unparse(body[0].value) == read):  # fmt: skip
            continue
        if not (len(body) == 3 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1
                and isinstance(body[0].targets[0], ast.Name) and ast.unparse(body[0].value) == read):  # fmt: skip
            return False
        held = body[0].targets[0].id
        test, last = body[1], body[2]
        if not (isinstance(test, ast.If) and not test.orelse and ast.unparse(test.test) == f"{held} is None"
                and len(test.body) == 1 and isinstance(test.body[0], ast.Return)
                and isinstance(test.body[0].value, ast.Constant)):  # fmt: skip
            return False
        if not (isinstance(last, ast.Return) and isinstance(last.value, ast.Name) and last.value.id == held):
            return False
        if held in (me, name):
            return False
    return True


def _display(node: ast.expr, chain: list[tuple[str, ast.ClassDef]]) -> Optional[tuple[list[str], bool]]:
    """``(strings, mapping)``: a display the builder reads, a positive list (R1513 3 (A)) -- a literal tuple or list of
    strings, or a dict with string keys (*mapping*: its keys); ``<x>.C`` with ``C`` a class constant of *chain* bound
    once to one of those; or literal strings concatenated onto one (``self.attributes + ("jobParamsTemplate",)``).
    None for any other part."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _display(node.left, chain), _display(node.right, chain)
        if left is None or right is None or left[1] or right[1]:
            return None
        return left[0] + right[0], False
    value: Optional[ast.expr] = node
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        bound = _bound_once(chain, node.attr)
        value = bound.value if isinstance(bound, ast.Assign) else None
    elif not isinstance(node, (ast.Tuple, ast.List, ast.Dict)):
        return None
    if value is None:
        return None
    try:
        held = ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if isinstance(held, dict) and all(isinstance(one, str) for one in held):
        return [str(one) for one in held], True
    if isinstance(held, (tuple, list)) and all(isinstance(one, str) for one in held):
        return [str(one) for one in held], False
    return None


def _names_at(tree: ast.AST, line: int, form: str, chain: list[tuple[str, ast.ClassDef]]) -> Optional[set[str]]:
    """The names the census's store by a computed name at *line* of *tree* (its form *form*, the receiver of a class
    whose MRO is *chain*) may store, where the builder reads them (R1513 3); None otherwise.

    (A) The name is an item of a display :func:`_display` reads: a ``for`` target over it (``for attr in
    self._attributes``; ``for i, attr in enumerate(D)``; ``for k, v in D.items()``, ``for k in D.keys()``), bound
    once in its function, or a subscript of it (``self._attributes[i]``).  (B) The name is the ``name`` parameter of
    the class's own ``__setattr__``, unrebound, handed on with ``self`` (``object.__setattr__(self, name, value)``):
    a funnel, which stores what each store reaching it names -- each its own hit, read by the census's boundary --
    so it adds no name (the empty set)."""
    if form not in _NAMES_READ:
        return None
    found = [(node, held) for node in ast.walk(tree) if isinstance(node, ast.Call) and node.lineno == line
             and (held := declared.stored_by_name(node)) is not None and held.kind == form
             and not (isinstance(held.name, ast.Constant) and isinstance(held.name.value, str))]  # fmt: skip
    if len(found) != 1 or found[0][1].name is None:
        return None
    call, held = found[0]
    funcs = [one for one in ast.walk(tree) if isinstance(one, _FUNCTIONS)
             and one.lineno <= call.lineno <= (one.end_lineno or one.lineno)]  # fmt: skip
    if not funcs:
        return None
    func = max(funcs, key=lambda one: one.lineno)
    name = held.name
    params = [one.arg for one in func.args.args]
    bound = declared.bound_in(func)
    if (func.name == "__setattr__" and any(func in cls.body for _file, cls in chain) and len(params) == 3
            and isinstance(name, ast.Name) and name.id == params[1] and isinstance(held.receiver, ast.Name)
            and held.receiver.id == params[0] and len(bound.get(params[0], [])) == 1
            and len(bound.get(params[1], [])) == 1):  # fmt: skip
        return set()
    if isinstance(name, ast.Subscript):
        shown = _display(name.value, chain)
        return set(shown[0]) if shown is not None and not shown[1] else None
    if not isinstance(name, ast.Name) or not bound.get(name.id):
        return None
    names: set[str] = set()
    for binding in bound[name.id]:
        drawn = _drawn(func, binding, chain)
        if drawn is None:
            return None
        names |= drawn
    return names


def _drawn(func: ast.AST, binding: ast.AST, chain: list[tuple[str, ast.ClassDef]]) -> Optional[set[str]]:
    """The strings *binding* (a name's binding in *func*) is handed from a display :func:`_display` reads: an
    assignment of a subscript of it (``attr = self._attributes[i]``), or a ``for`` target over it (``for attr in D``;
    ``for i, attr in enumerate(D)``; ``for attr, value in zip(D, row)``; ``for k, v in D.items()``, ``for k in
    D.keys()``); None otherwise (a parameter, any other binding or display)."""
    assigned = next((one for one in ast.walk(func) if isinstance(one, ast.Assign) and len(one.targets) == 1
                     and one.targets[0] is binding), None)  # fmt: skip
    if assigned is not None:
        if not isinstance(assigned.value, ast.Subscript):
            return None
        shown = _display(assigned.value.value, chain)
        return set(shown[0]) if shown is not None and not shown[1] else None
    loop = instancestores._loop_of(func, binding)
    if loop is None:
        return None
    target, source = loop
    method = source.func.attr if isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute) else None
    if isinstance(source, ast.Call) and (source.args or source.keywords):
        called = source.func.id if isinstance(source.func, ast.Name) else None
        if source.keywords or not isinstance(target, ast.Tuple) or len(target.elts) != 2:
            return None
        if called == "enumerate" and len(source.args) == 1 and target.elts[1] is binding:
            shown = _display(source.args[0], chain)
        elif called == "zip" and len(source.args) == 2 and target.elts[0] is binding:
            shown = _display(source.args[0], chain)
        else:
            return None
        return set(shown[0]) if shown is not None else None
    if method in ("items", "keys") and isinstance(source, ast.Call) and isinstance(source.func, ast.Attribute):
        shown = _display(source.func.value, chain)
        first = target.elts[0] if method == "items" and isinstance(target, ast.Tuple) and target.elts else target
        return set(shown[0]) if shown is not None and shown[1] and first is binding else None
    if target is not binding:
        return None
    shown = _display(source, chain)
    return set(shown[0]) if shown is not None else None


def _shadowed(marks: "_Marks", types: Any, index: Any, chains: list[list[tuple[str, ast.ClassDef]]],
              names: set[str], trees: Mapping[str, ast.AST]) -> bool:
    """Whether an instance attribute named one of *names* (the attribute lists the packs iterate) may be stored on an
    object whose class is of *chains*, by the instance-stores census (R1511, R1513): any every-name mark; a name mark
    of it; a pair mark of it on a class of *chains* but the class-body binding (the constant itself, or one the MRO
    shadows); a class of *chains* whose order is not read; a class of *chains* the census marks otherwise than by
    :data:`_MARKS_KEPT` or by a store by a computed name whose names :func:`_names_at` reads without them."""
    if marks.every or names & marks.names:
        return True
    for chain in chains:
        for file, cls in chain:
            record = index.record_of(cls)
            if record is None or record.key in marks.unordered:
                return True
            spelled = f"{record.key.module.path}:{record.key.qualname}"
            if any(form != "class-body binding" for one in names for form in marks.pairs.get(f"{spelled}.{one}", ())):
                return True
            own = types.mro(file, cls)
            for hit in marks.classes.get(spelled, ()):
                if hit["form"] in _MARKS_KEPT:
                    continue
                tree = trees.get(hit["module"])
                stored = _names_at(tree, hit["line"], hit["form"], own) if tree is not None else None
                if stored is None or stored & names:
                    return True
    return False


@dataclass
class _Marks:
    """The instance-stores census's hits, by what they mark (the census's own spellings, ``path:qualname``)."""

    every: bool
    names: set[str]
    pairs: dict[str, set[str]]
    classes: dict[str, list[dict[str, Any]]]
    unordered: frozenset

    @classmethod
    def of(cls, instances: Any) -> "_Marks":
        pairs: dict[str, set[str]] = {}
        classes: dict[str, list[dict[str, Any]]] = {}
        names: set[str] = set()
        every = False
        for hit in instances.hits:
            marks = hit["marks"]
            every = every or bool(marks["every name"])
            names.update(marks["names"])
            for one in marks["pairs"]:
                pairs.setdefault(one, set()).add(hit["form"])
            for one in marks["classes"]:
                classes.setdefault(one, []).append(hit)
        return cls(every, names, pairs, classes, frozenset(instances.unordered))


@dataclass
class _ClassStores:
    """The stores on a class object made outside its body (R1518): ``C.x = v``, ``setattr(C, "x", v)``,
    ``type.__setattr__(C, "x", v)`` anywhere in the corpus, a classmethod's ``cls.x = v`` included -- each as (the name
    lowered, None where computed; whether the value is a literal constant, :func:`_literal`; the site), by the class
    the receiver may be the class object of, as the build's mypy reading types it (a ``ClassObject``).

    A stated limit: a receiver whose type is not read (mypy's Unknown, an ``Any``) is not counted.  Counted as any
    class's, it opens every "raw" store on the pins: their untyped receivers are instances by the code
    (``job.jobDispatcherErrorCode = ErrorCode.EC_SendError`` in Watcher), and SpecBase's ``super().__setattr__`` is
    its own setattr's forwarding; the one class object stored on untyped, ``installSC(cls)``'s ``setattr(cls, sc,
    val)``, stores the ``SC_*`` status codes."""

    by_class: dict[Any, list[tuple[Optional[str], bool, str]]]

    @classmethod
    def of(cls, index: Any, typed: Any, span_of: Callable[[Any, ast.AST], Span]) -> "_ClassStores":
        from bamboo.codemap.core import types_mypy

        by_class: dict[Any, list[tuple[Optional[str], bool, str]]] = {}
        for module, tree in index.trees.items():
            for receiver, name, value, line in _stores_on(tree):
                held = (name.lower() if name is not None else None, value is not None and _literal(value),
                        f"{module.path}:{line}")  # fmt: skip
                found = typed.receiver_classes(span_of(module, receiver))
                if isinstance(found, types_mypy.Unknown):
                    continue  # the stated limit above
                for one in found:
                    if isinstance(one, types_mypy.ClassObject):
                        by_class.setdefault(one.cls, []).append(held)
        return cls(by_class)

    def opens(self, index: Any, chain: list[tuple[str, ast.ClassDef]], names: Optional[set[str]]) -> bool:
        """Whether a store on the class object of a class of *chain* may put a non-literal value at a filled name
        (*names*, lowered; None: any name) -- R1509's literal rule outside the class body."""
        stores: list[tuple[Optional[str], bool, str]] = []
        for _file, cls in chain:
            record = index.record_of(cls)
            if record is None:
                return True
            stores.extend(self.by_class.get(record.key, ()))
        return any(not literal and (name is None or names is None or name in names) for name, literal, _site in stores)


def _stores_on(tree: ast.AST) -> list[tuple[ast.expr, Optional[str], Optional[ast.expr], int]]:
    """Every attribute store of *tree* by an attribute target or a call storing by name (``setattr``,
    ``__setattr__``): (receiver, name or None where computed, the value where one expression gives it -- a plain or
    annotated assignment, a call's value argument -- else None, line).  A ``del`` stores nothing."""
    found: list[tuple[ast.expr, Optional[str], Optional[ast.expr], int]] = []
    valued: dict[int, Optional[ast.expr]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    valued[id(target)] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute):
            valued[id(node.target)] = node.value
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            found.append((node.value, node.attr, valued.get(id(node)), node.lineno))
        elif isinstance(node, ast.Call):
            held = declared.stored_by_name(node)
            called = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if held is None or held.receiver is None or called in ("delattr", "__delattr__"):
                continue
            name = held.name.value if isinstance(held.name, ast.Constant) and isinstance(held.name.value, str) \
                else None
            through = len(node.args) >= 1 and node.args[0] is held.receiver
            value = node.args[2] if through and len(node.args) == 3 else (
                node.args[1] if not through and len(node.args) == 2 else None)  # fmt: skip
            found.append((held.receiver, name, value, node.lineno))
    return found


def _own_setattr(chain: list[tuple[str, ast.ClassDef]]) -> bool:
    return any(isinstance(stmt, ast.FunctionDef) and stmt.name == "__setattr__"
               for _file, cls in chain for stmt in cls.body)  # fmt: skip


def _index_of(func: ast.AST, row: ast.expr) -> Optional[int]:
    """The constant index *row* takes of the rows: ``res[0]``, or a name every binding of which is such an element."""
    if isinstance(row, ast.Subscript) and isinstance(row.slice, ast.Constant) and type(row.slice.value) is int:
        return row.slice.value
    if isinstance(row, ast.Name):
        values = [node.value for node in ast.walk(func) if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == row.id for t in node.targets)]  # fmt: skip
        found = {_index_of(func, value) for value in values} if values else {None}
        return found.pop() if len(found) == 1 else None
    return None


def _pick(func: ast.AST, origins: list[Any], row: ast.expr) -> tuple[str, Optional[int]]:
    picks = {origin.pick for origin in origins if origin.shape == callfacts.ROW}
    if len(picks) != 1 or len(origins) != sum(1 for one in origins if one.shape == callfacts.ROW):
        return "open", None
    (pick,) = picks
    if pick == fills.PICK_AT:
        index = _index_of(func, row)
        return (pick, index) if index is not None else ("open", None)
    return (pick, None) if pick in (fills.PICK_ONE, fills.PICK_EACH) else ("open", None)


def _reads(reader: Any, func: ast.AST, origins: list[Any]) -> list[ast.Call]:
    """The calls of the runs whose region or tail holds a fetch of *origins* (as fills._Reader.reads finds them)."""
    runs, regions = reader.runs()
    found: dict[int, ast.Call] = {}
    for origin in origins:
        line = origin.fetch.lineno
        for run in runs:
            region = regions.get(run.call.lineno)
            tail = sql.tail_of(func, run.call.lineno)  # type: ignore[arg-type]
            held = region is not None and region[0] <= line <= region[1]
            if held or (tail is not None and tail[0] <= line <= tail[1]):
                found[id(run.call)] = run.call
    return list(found.values())


def verdict_in(fragment: Any) -> Callable[[str], str]:
    """A premise key's verdict as *fragment* records it: a census key's, its census's (core.census.premise_of, the
    stamp's censuses written first); a view-only key's (subclasses-in-corpus), assumed.  A census key whose census the
    fragment does not record raises: the fills are built after the stamp."""

    def verdict(key: str) -> str:
        if key not in core_census.PREMISE_KEYS:
            return core_census.ASSUMED
        found = core_census.premise_of(fragment, key)
        if found is None:
            raise ValueError(f"premise {key!r}: its census is not in the fragment's stamp")
        return found

    return verdict


def selects(runs: Iterable[StatementRun], statements: Iterable[Statement]) -> frozenset[SiteKey]:
    """The calls that run a SELECT and nothing else: every text of the run is read (:attr:`StatementRun.complete`), and
    each is one.  What a row fetched after the call comes from."""
    ops = {one.key: one.op for one in statements}
    return frozenset(run.site for run in runs
                     if run.complete and run.statements and all(ops.get(one) == "select" for one in run.statements))  # fmt: skip


def build(modules: Iterable[Any], calls: Any, index: Any, span_of: Callable[[Any, ast.AST], Span],
          read_at: Collection[SiteKey], texts: Mapping[tuple[str, int], list[str]],
          instances: Any, verdict_of: Callable[[str], str]) -> tuple[list[Fill], Counts]:  # fmt: skip
    """Every fill of *modules* (``rel_path`` and ``tree``) as a :class:`Fill`, in source order, and the counts.
    *read_at*: the calls that run a SELECT and nothing else (:func:`selects`); *texts*: the Statements' rendered texts by
    their run's ``(path, line)``; *instances*: the build's instance-stores census (core.instancestores.census); *verdict_of*:
    a premise key's verdict (:func:`verdict_in` the fragment, its censuses stamped).  Run where the build reads
    statements (sql.across_calls, the schema, the queue registry)."""
    found: list[Fill] = []
    counts = Counts()
    marks = _Marks.of(instances)
    trees = {held.path: tree for held, tree in index.trees.items()}
    class_stores = _ClassStores.of(index, calls.typed, span_of)
    for source in modules:
        module = index.module_at(source.rel_path)
        if module is None or not hasattr(module, "path"):
            continue
        for func in ast.walk(source.tree):
            if not isinstance(func, _FUNCTIONS):
                continue
            targets: list[ast.AST] = []
            for node in ast.walk(func):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "pack" \
                        and len(node.args) == 1 and not node.keywords and isinstance(node.func.value, ast.Name):
                    targets.append(node)
                elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                      and isinstance(node.targets[0], ast.Tuple)
                      and any(isinstance(one, ast.Attribute) for one in node.targets[0].elts)):  # fmt: skip
                    targets.append(node)
            if not targets:
                continue
            reader = fills._Reader(func)  # type: ignore[arg-type]
            for node in sorted(targets, key=lambda one: (getattr(one, "lineno", 0), getattr(one, "col_offset", 0))):
                fill = _fill(calls, reader, source.rel_path, module, func, node, span_of, read_at, texts, counts,
                             marks, trees, class_stores, verdict_of)  # fmt: skip
                if fill is not None:
                    found.append(fill)
    counts.fills = len(found)
    return found, counts


def _fill(calls: Any, reader: Any, file: str, module: Any, func: ast.AST, node: ast.AST, span_of: Callable,
          read_at: Collection[SiteKey], texts: Mapping[tuple[str, int], list[str]], counts: Counts,
          marks: _Marks, trees: Mapping[str, ast.AST], class_stores: _ClassStores,
          verdict_of: Callable[[str], str]) -> Optional[Fill]:  # fmt: skip
    pack = isinstance(node, ast.Call)
    row = node.args[0] if isinstance(node, ast.Call) else node.value  # type: ignore[attr-defined]
    origins = reader.origins(row)
    if not pack and origins is None:
        return None  # a tuple of attributes not from a fetched row: no fill
    origins = origins or []
    pick, index = _pick(func, origins, row) if pack else (("one", None) if origins and all(
        one.shape == callfacts.ROW and one.pick == fills.PICK_ONE for one in origins) else ("open", None))  # fmt: skip
    runs = _reads(reader, func, origins) if origins else []
    read_sites = [call for call in runs if SiteKey(span_of(module, call), "call") in read_at]
    read = SiteKey(span_of(module, read_sites[0]), "call") if len(runs) == 1 and len(read_sites) == 1 else None
    if pack:
        assert isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        assert isinstance(node.func.value, ast.Name)
        obj = node.func.value
        found, how = _class_of(calls, file, func, obj, node.lineno)
        counts.classes[how] += 1
        cls_name = found[1].name if found is not None else None
        attributes: Union[str, tuple[AttributeKey, ...]] = OPEN
        store = OPEN
        declared_class = how == "declared"
        if found is not None:
            chains = _chains(calls, found, how)
            packs = [_pack_of(chain) for chain in chains]
            lists = [_class_constant(chain, pack[0]) if pack is not None else None
                     for chain, pack in zip(chains, packs, strict=True)]  # fmt: skip
            attrs = lists[0] if all(one is not None and one == lists[0] for one in lists) else None
            renders = [texts.get((file, call.lineno), []) for call in runs]
            if attrs is not None and read is not None and renders and all(renders) and all(
                [(item.column or "").lower() for item in (sqltext.select_items(text) or ())]
                == [one.lower() for one in attrs] for each in renders for text in each
            ) and not any(_unread_class(calls.types, chain) or not _getattribute_kept(chain) for chain in chains) and (
                not _shadowed(marks, calls.types, calls.index, chains, {pack[0] for pack in packs if pack is not None},
                              trees)):  # fmt: skip
                attributes = ALL
            names = {one.lower() for one in attrs} if attrs is not None else None
            if all(pack is not None and pack[1] == _RAW_STORE for pack in packs) and not any(
                    _data_descriptor(calls.types, chain, names) or class_stores.opens(calls.index, chain, names)
                    for chain in chains):  # fmt: skip
                store = RAW
        site: Union[SiteKey, Span] = SiteKey(span_of(module, node), "call")
        name = obj.id
    else:
        assert isinstance(node, ast.Assign)
        elts = node.targets[0].elts  # type: ignore[attr-defined]
        keys: list[AttributeKey] = []
        store = RAW
        declared_class = False
        for elt in elts:
            if not (isinstance(elt, ast.Attribute) and isinstance(elt.value, ast.Name)):
                keys = []
                break
            found, how = _class_of(calls, file, func, elt.value, node.lineno)
            if found is None:
                keys = []
                break
            record = calls.index.record_of(found[1])
            if record is None:
                keys = []
                break
            keys.append(AttributeKey(record.key, elt.attr))
            declared_class = declared_class or how == "declared"
            chains = _chains(calls, found, how)
            if any(_own_setattr(chain) or _data_descriptor(calls.types, chain, {elt.attr.lower()})
                   or class_stores.opens(calls.index, chain, {elt.attr.lower()}) for chain in chains):  # fmt: skip
                store = OPEN
        attributes = tuple(keys) if keys else OPEN
        if not keys:
            store = OPEN
        cls_name = None
        site = span_of(module, node)
        name = ", ".join(ast.unparse(one) for one in elts)
    counts.picks[pick] += 1
    counts.attributes["tuple" if isinstance(attributes, tuple) else attributes] += 1
    counts.stores[store] += 1
    if read is None:
        counts.read_null.append(f"{file}:{getattr(node, 'lineno', '?')}")
    # the premises the values rest on (R1512): "all" on the instance-stores census, "raw" by a declared class on every
    # corpus subclass's MRO read; none where the value is open; in the fields' order, once each
    premises = tuple((key, verdict_of(key)) for key, holds in ((INSTANCE_STORES_SEEN, attributes == ALL),
                     (SUBCLASSES_IN_CORPUS, store == RAW and declared_class)) if holds)  # fmt: skip
    return Fill(site=site, object=name, cls=cls_name, pick=pick, index=index, read=read, attributes=attributes,
                store=store, premises=premises)  # fmt: skip
