"""What a flush of an object's changed columns may write that no store on that object gave (design_changedset d2; the
auditor's R1675 - R1689, the querier's 3.15.108).

A spec object keeps the names of its changed columns (``_changedAttrs``).  A flush by bindUpdateChangesExpression
(``Write.changed_set``) writes those columns, each with the value the object holds then.  So a name that comes into the
set without a store on the object makes the flush write back a loaded value.  Two ways are read here:

- **A name forced in**: a method storing ``getattr(self, name)`` into the set under its own parameter
  (``forceUpdate("oldStatus")``), each call a :class:`Forced`; its attribute None where the argument is no constant: any
  column.  Every other use of a set that may enter a name is one with None too, wherever in the files it stands, of each
  class its object may be (:func:`_unread_uses`): only the forms known to enter none are left out.
- **A set two objects share**: ``copy.copy`` hands on the dict itself, by the object's ``__dict__`` or by the state
  ``__getstate__`` / ``__setstate__`` pass (JobSpec, where reserveChangedState is on: a flag per process, read as
  possibly on).  A store on one then puts the name into the other's set.  So does a shallow copy of an object's
  ``__dict__``.  Each site is a :class:`Copied` of every class the object may be; of an object mypy gives no class it
  may be any (*unread*).  A pickle and ``copy.deepcopy`` make a new dict.

These are the ways found, not a proof that there are no others: which flushes a copied object reaches is not walked.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.corpus import DefIndex, span_of
from bamboo.codemap.core.keys import AttributeKey, DefKey, KeyFormError, Module, SiteKey
from bamboo.codemap.core.keys import from_json as key_from_json
from bamboo.codemap.core.keys import to_json as key_json

#: The attribute a spec object keeps its changed columns' names in.
CHANGED = "_changedAttrs"
#: What copy.copy does with the set (ChangedSet.kept): each hands it on, or may.
SHARED, BY_STATE, UNREAD = KEPT = ("shared", "by-state", "unread")
#: How an object is copied (Copied.how).
COPY, DICT = "copy.copy", "__dict__"
#: The keys-schema versions whose fragments carry the records in this meaning.
CHANGED_SET_KEYS = ("0.45.31", "0.45.32", "0.45.33", "0.45.34", "0.45.35", "0.45.36", "0.45.37", "0.45.38",
                    "0.45.39", "0.45.41", "0.45.42", "0.45.43", "0.45.45", "0.45.46",
                    "0.45.47", "0.45.48", "0.45.49", "0.45.50", "0.45.51", "0.45.52", "0.45.53", "0.45.54", "0.45.55", "0.45.56", "0.45.57")  # fmt: skip

_HOOKS = frozenset({"__copy__", "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__", "__getnewargs__",
                    "__getnewargs_ex__"})  # fmt: skip
#: What reads a set, takes a name out or empties it: by a method of its own, by a call it is handed to.
_READS = ("pop", "popitem", "get", "keys", "values", "items", "clear", "copy", "__contains__", "__len__")
_READERS = ("len", "bool", "list", "tuple", "set", "sorted", "dict", "str", "repr")
_DICT_COPIES = ("update", "copy", "setdefault", "__ior__", "__or__")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True)
class Forced:
    """A call that puts the name *attribute* into the set of an object of the class (None: any name)."""

    attribute: Optional[str]
    site: SiteKey


@dataclass(frozen=True)
class Copied:
    """A place an object is copied with its changed set shared: *how*, :data:`COPY` or :data:`DICT`."""

    site: SiteKey
    how: str


@dataclass(frozen=True)
class ChangedSet:
    """The class *cls* whose objects keep a changed set: what copy.copy does with it (*kept*), and the names *forced*
    into the set, and the *copies*, of an object of the class or of one below it."""

    cls: DefKey
    kept: str
    forced: tuple[Forced, ...] = ()
    copies: tuple[Copied, ...] = ()


class ChangedSetsMissing(LookupError):
    """The fragment's keys schema carries no changed-set records (an older or unstamped dump)."""


class ChangedSets:
    """The records of a fragment, by class."""

    def __init__(self, records: Iterable[ChangedSet], unread: Iterable[Copied] = ()) -> None:
        self.records = tuple(records)
        #: the copies of an object mypy gives no class: of any class
        self.unread = tuple(unread)
        self._by_class = {one.cls: one for one in self.records}

    @classmethod
    def of_fragment(cls, fragment: Any) -> ChangedSets:
        """The records *fragment* carries, a build's or a dump's; raises :class:`ChangedSetsMissing` on another keys
        schema's."""
        version = getattr(fragment, "keys_schema", None)
        if version not in CHANGED_SET_KEYS:
            raise ChangedSetsMissing(f"keys schema {version!r} carries no changed-set records ({CHANGED_SET_KEYS})")
        return cls((changed_set_from_json(one) for one in fragment.changed_sets),
                   (copied_from_json(one) for one in fragment.copies_unread))  # fmt: skip

    def of(self, cls: DefKey) -> Optional[ChangedSet]:
        """The record of *cls*, None where its objects keep no changed set."""
        return self._by_class.get(cls)

    def may_write_unstored(self, attribute: AttributeKey) -> Optional[bool]:
        """Whether a flush of an object's changed columns may write *attribute* with a value no store on that object
        gave: True where a way is read, None where only a copy of an unread class may be one, or the class has no
        record; False where no way was found -- of the ways looked for (the module), which is no proof."""
        held = self._by_class.get(attribute.owner) if isinstance(attribute.owner, DefKey) else None
        if held is None:
            return None
        if held.copies or any(one.attribute in (None, attribute.name) for one in held.forced):
            return True
        return None if self.unread else False


# --- the census ---


class _Forcer(NamedTuple):
    """A method that stores getattr(self, name) into the set under its parameter: its class, its name, the parameter's
    place among a bound call's arguments and its name."""

    cls: DefKey
    method: str
    position: int
    parameter: str


def census(index: DefIndex, past: Iterable[tuple[Module, ast.Module]], bases: ClassBases,
           classes_at: Callable[[Any], Any], any_class: Callable[[Any], bool]) -> ChangedSets:  # fmt: skip
    """The records of the corpus.  *past*: the files it walks past, which mypy gives no types; *classes_at*: mypy's
    classes of the value at a Span (Types.receiver_classes), *any_class*: whether a type names no class
    (Types.any_class)."""
    nodes = {key: node for module, tree in index.trees.items() for node in ast.walk(tree)
             if isinstance(node, ast.ClassDef) and (record := index.record_of(node)) is not None
             for key in [record.key]}  # fmt: skip
    lines = {key: bases.order(key) for key in nodes}
    names_it = {key for key, node in nodes.items() if _names_the_set(node)}
    holders = [key for key in nodes if names_it & set(lines[key] or [key])]
    kept = {key: _kept([nodes[one] for one in lines[key] or [key]], lines[key] is not None) for key in holders}
    forced: dict[DefKey, list[Forced]] = {key: [] for key in holders}
    copies: dict[DefKey, list[Copied]] = {key: [] for key in holders}
    unread: list[Copied] = []
    family = {key: {one for some in bases.below(key) for one in some} for key in nodes}
    #: by the class an object is read as: the holders at or below it, one of which the object may be, and those above
    #: it, whose records speak of the classes below them too (R1760)
    held_by = {key: [one for one in holders if one in family[key] or key in family[one]] for key in nodes}

    def holders_at(module: Module, node: ast.expr) -> Optional[list[DefKey]]:
        """The holders the value of *node* may be of; None where its class is not read."""
        found = classes_at(span_of(module, node)) if module in index.trees else None
        if not isinstance(found, tuple) or any(any_class(one) for one in found):
            return None
        return list(dict.fromkeys(k for one in found if isinstance(one, DefKey) for k in held_by.get(one, ())))

    def site(module: Module, node: ast.AST) -> SiteKey:
        return SiteKey(span_of(module, node), "call")

    forcers: list[_Forcer] = []
    read: set[int] = set()
    for key, owner in nodes.items():
        for method in owner.body:
            if isinstance(method, _FUNCTIONS):
                found, stores = _entries(key, method)
                forcers.extend(found)
                read |= stores
    for module, tree in [*index.trees.items(), *past]:
        parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for given, use in _unread_uses(tree, parents, read):  # any name may enter the set, of an object it may be of
            at = holders_at(module, given) if given is not None else None
            for one in holders if at is None else at:
                forced[one].append(Forced(None, site(module, use)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                for forcer in forcers:
                    if node.func.attr != forcer.method:
                        continue
                    at = holders_at(module, node.func.value)
                    for one in held_by[forcer.cls]:
                        if at is None or one in at:
                            forced[one].append(Forced(_argument(node, forcer), site(module, node)))
            copied = _copied(module, node, parents, bases)
            if copied is not None:
                at = holders_at(module, copied[0])
                made = Copied(site(module, node), copied[1])
                if at is None:
                    unread.append(made)
                for one in at or ():
                    copies[one].append(made)
    records = [ChangedSet(key, kept[key], tuple(forced[key]), tuple(copies[key])) for key in holders]
    return ChangedSets(records, unread)


def _names_the_set(node: ast.AST) -> bool:
    return any(_is_set(one) or (isinstance(one, ast.Constant) and one.value == CHANGED) for one in ast.walk(node))


def _kept(line: list[ast.ClassDef], read: bool) -> str:
    """What copy.copy does with the set of an object whose class's order is *line* (*read*: whether it was)."""
    if not read:
        return UNREAD
    hooks: dict[str, ast.AST] = {}
    for one in (statement for node in line for statement in node.body):
        names = [one.name] if isinstance(one, _FUNCTIONS) else []
        if isinstance(one, ast.Assign):
            names = [target.id for target in one.targets if isinstance(target, ast.Name)]
        for name in names:
            if name in _HOOKS:
                hooks.setdefault(name, one)
    if not hooks:
        return SHARED
    by_state = set(hooks) == {"__getstate__", "__setstate__"} and all(_names_the_set(one) for one in hooks.values())
    return BY_STATE if by_state else UNREAD


def _entries(cls: DefKey, method: Any) -> tuple[list[_Forcer], set[int]]:
    """The stores ``self._changedAttrs[name] = value`` of *method* of *cls* this reads: those making it a forcer, and by
    id() every one read -- a forcer's, one of ``__setattr__`` (it stores the value it is given), and one beside a store
    of the same value on the object (``object.__setattr__(self, attr, value)``: take_over_changes)."""
    params = [one.arg for one in (*method.args.posonlyargs, *method.args.args)]
    me = params[0] if params else ""
    forcers: list[_Forcer] = []
    read: set[int] = set()
    blocks = [getattr(node, name) for node in ast.walk(method) for name in ("body", "orelse", "finalbody")
              if isinstance(getattr(node, name, None), list)]  # fmt: skip
    for block in blocks:
        for i, statement in enumerate(block):
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            for target in targets:
                if not (isinstance(target, ast.Subscript) and ast.unparse(target.value) == f"{me}.{CHANGED}"):
                    continue
                name, value = ast.unparse(target.slice), ast.unparse(statement.value)
                if name in params[1:] and value == f"getattr({me}, {name})":
                    forcers.append(_Forcer(cls, method.name, params.index(name) - 1, name))
                elif method.name != "__setattr__" and \
                        f"object.__setattr__({me}, {name}, {value})" not in {ast.unparse(one) for one in block[:i]}:
                    continue
                read.add(id(target))
    return forcers, read


def _unread_uses(tree: ast.Module, parents: Mapping[int, ast.AST],
                 read: set[int]) -> Iterator[tuple[Optional[ast.expr], ast.AST]]:  # fmt: skip
    """Every use of a changed set in *tree* that may enter a name and is not read, with the object whose set it is
    (None: not known): all but a store of *read* (:func:`_entries`), a use that only reads the set, takes a name out of
    it or empties it, and what ``__getstate__`` / ``__setstate__`` do (:func:`_kept`).  So a form nobody thought of is
    one."""
    for node in ast.walk(tree):
        spelled = isinstance(node, ast.Constant) and node.value == CHANGED
        if not (spelled or _is_set(node) or (isinstance(node, ast.Name) and node.id == CHANGED)):
            continue
        around = _around(node, parents)
        if isinstance(around, _FUNCTIONS) and around.name in ("__getstate__", "__setstate__"):
            continue
        up = parents.get(id(node))
        if isinstance(node, ast.Attribute):
            if not _harmless(node, up, parents, read):
                yield node.value, node
        elif isinstance(node, ast.Name):  # in a class body: one set for all its objects; elsewhere another thing's name
            if not (isinstance(up, ast.AnnAssign) and up.value is None):
                yield None, node
        elif isinstance(up, ast.Call):  # setattr(x, "_changedAttrs", v), object.__setattr__(..), x._orig_setattr(..)
            called = ast.unparse(up.func)
            stores = called.rsplit(".", 1)[-1].endswith(("setattr", "setattr__"))
            if called == "hasattr" or (stores and _empty(up.args[-1])):
                continue
            yield (up.args[0] if up.args[0] is not node else
                   up.func.value if isinstance(up.func, ast.Attribute) else None), node  # fmt: skip
        elif not _is_slot(node, parents) and not isinstance(up, ast.Compare):
            yield None, node


def _harmless(node: ast.Attribute, up: Optional[ast.AST], parents: Mapping[int, ast.AST], read: set[int]) -> bool:
    """Whether the use *node* of a set, of parent *up*, enters no name but those *read* accounts for, and hands the set
    on to no one."""
    if isinstance(node.ctx, ast.Store):
        return isinstance(up, (ast.Assign, ast.AnnAssign)) and up.value is not None and _empty(up.value)
    if isinstance(node.ctx, ast.Del):
        return True
    if isinstance(up, ast.Subscript) and up.value is node:
        return not isinstance(up.ctx, ast.Store) or id(up) in read
    if isinstance(up, ast.Attribute):
        above = parents.get(id(up))
        return isinstance(above, ast.Call) and above.func is up and up.attr in _READS
    if isinstance(up, ast.Call):
        return node in up.args and ast.unparse(up.func) in _READERS
    return isinstance(up, (ast.Compare, ast.For, ast.comprehension)) or _tested(node, parents)


def _tested(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    """Whether only the truth of *node* is asked: its value goes nowhere (``x._changedAttrs or {}`` hands it on)."""
    up = parents.get(id(node))
    if isinstance(up, ast.BoolOp):
        return _tested(up, parents)
    return (isinstance(up, ast.UnaryOp) or
            (isinstance(up, (ast.If, ast.While, ast.IfExp, ast.Assert)) and up.test is node))


def _is_slot(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    """Whether *node* stands in a class's ``__slots__``."""
    one: Optional[ast.AST] = node
    while one is not None and not isinstance(one, ast.stmt):
        one = parents.get(id(one))
    return isinstance(one, ast.Assign) and [ast.unparse(target) for target in one.targets] == ["__slots__"]


def _empty(value: ast.expr) -> bool:
    return ast.unparse(value) in ("{}", "dict()")


def _around(node: ast.AST, parents: Mapping[int, ast.AST]) -> Optional[ast.AST]:
    """The function *node* is in, None at a module's or a class's level."""
    one = parents.get(id(node))
    while one is not None and not isinstance(one, _FUNCTIONS):
        one = parents.get(id(one))
    return one


def _is_set(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == CHANGED


def _argument(call: ast.Call, forcer: _Forcer) -> Optional[str]:
    """The name *call* forces in, None where it is no constant."""
    if any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords):
        return None
    given = (call.args[forcer.position] if forcer.position < len(call.args)
             else next((one.value for one in call.keywords if one.arg == forcer.parameter), None))  # fmt: skip
    return given.value if isinstance(given, ast.Constant) and isinstance(given.value, str) else None


def _copied(module: Module, node: ast.AST, parents: Mapping[int, ast.AST],
            bases: ClassBases) -> Optional[tuple[ast.expr, str]]:  # fmt: skip
    """The object *node* copies with its set shared, and how: a call of copy.copy, or a shallow copy of its
    ``__dict__``."""
    if isinstance(node, ast.Call) and node.args and "copy.copy" in bases.outside(module, node.func):
        return node.args[0], COPY
    whole = _dict_of(node)
    if whole is None:
        return None
    up = parents.get(id(node))
    above = parents.get(id(up)) if up is not None else None
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        return whole, DICT
    if isinstance(up, ast.Attribute):  # y.__dict__.copy(), x.__dict__.update(...)
        return (whole, DICT) if up.attr in _DICT_COPIES and isinstance(above, ast.Call) else None
    if isinstance(up, ast.Call):  # handed on: dict(y.__dict__), copy.copy(vars(y)), x.__dict__.update(y.__dict__)
        return (whole, DICT) if node in up.args else None
    kinds = (ast.AugAssign, ast.BinOp, ast.Starred, ast.keyword, ast.Dict, ast.Return, ast.Assign, ast.AnnAssign,
             ast.NamedExpr)  # fmt: skip
    return (whole, DICT) if isinstance(up, kinds) else None


def _dict_of(node: ast.AST) -> Optional[ast.expr]:
    """The object whose ``__dict__`` *node* is, by the attribute or by vars()."""
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return node.value
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "vars" and len(node.args) == 1:
        return node.args[0]
    return None


# --- JSON ---


def changed_set_json(one: ChangedSet) -> dict[str, Any]:
    return {"cls": key_json(one.cls), "kept": one.kept,
            "forced": [{"attribute": q.attribute, "site": key_json(q.site)} for q in one.forced],
            "copies": [copied_json(q) for q in one.copies]}  # fmt: skip


def copied_json(one: Copied) -> dict[str, Any]:
    return {"site": key_json(one.site), "how": one.how}


def _site(value: Any) -> SiteKey:
    made = key_from_json(value, "SiteKey")
    assert isinstance(made, SiteKey)
    return made


def copied_from_json(value: Mapping[str, Any]) -> Copied:
    if set(value) != {"site", "how"} or value["how"] not in (COPY, DICT):
        raise KeyFormError(f"a copied object's record: {dict(value)}")
    return Copied(_site(value["site"]), value["how"])


def changed_set_from_json(value: Mapping[str, Any]) -> ChangedSet:
    if set(value) != {"cls", "kept", "forced", "copies"} or value["kept"] not in KEPT:
        raise KeyFormError(f"a changed set's fields: {sorted(value)}, kept {value.get('kept')!r}")
    cls = key_from_json(value["cls"], "DefKey")
    assert isinstance(cls, DefKey)
    forced = tuple(Forced(one["attribute"], _site(one["site"])) for one in value["forced"])
    return ChangedSet(cls, value["kept"], forced, tuple(copied_from_json(one) for one in value["copies"]))
