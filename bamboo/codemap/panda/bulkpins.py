"""The bulk tie's pinned list (spec v0.45.11: "a pinned list, re-read at each pin move, with the facts named"; the
auditor's R1079 - R1081): whether an object, or its class, may answer a looked-up name otherwise than by the def
:meth:`ColumnMethods.lookup` reads -- through a store of that name on an instance or on a class object.

:meth:`Pins.opening` lists, for a name and the class set its lookup rests on (the classes of the MROs of the receiver's
class and of every class below, with the outside classes in them), every store that may reach it:

- a store naming it, by any form (an assignment, setattr, ``__setattr__``, ``object.__setattr__``, a ``__dict__``
  item: panda.stores), on any receiver;
- a store naming ``__class__`` or ``__dict__`` on a related receiver;
- a store of a computed name on a related receiver, unless it is a pinned site whose facts hold (:data:`PINNED_SITES`);
- a write to an object's ``__dict__`` by a call (``x.__dict__.update``, ``vars(x).update``, ``vars(x)[k] = v``) on a
  related receiver.

A receiver is related (R1081 A, B) where mypy types it as an instance or a class object of a class of the set, as
``object`` or an outside class of the set's MROs, or not at all; ``self`` / ``cls`` / ``super()`` by their method's
class.  Any store listed opens the lookup: the census then reads no fresh answer, forward or spread there.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from bamboo.codemap.core.keys import DefKey, Module
from bamboo.codemap.panda import stores


@dataclass(frozen=True)
class PinnedSite:
    """A store of a computed name whose names are bounded by facts of its own (R1080 1 / 2, R1081 C): its module, its
    function, the hash of the statement that bounds the name (:func:`statement_hash`), the kind of bound, and the
    constant the bound reads."""

    path: str
    function: str
    statement: str
    kind: str
    bound: str = ""


#: The bound read from the owner class's tuple literal *bound*: bound once at the class body's top level, bound by no
#: other class of the set, stored nowhere in the corpus, and not holding the looked-up name.
CLASS_ATTRIBUTES = "class attributes"
#: A ``__setattr__`` of a class of the set forwarding the name a store elsewhere gives (every one counted at its
#: source).
STORE_HOOK = "store hook"
#: Names under ``if attr.endswith(patt)`` for each suffix of the statement's literal list: the looked-up name ends with
#: none of them.
SUFFIX_GUARD = "suffix guard"
#: The keys of the module's dict literal *bound*: bound once, at its module's top level, never stored, rebound or
#: changed in the corpus, and not holding the looked-up name.
MODULE_DICT_KEYS = "module dict keys"

#: The pinned sites, read by hand on pins s and j alike (the line numbers are pin s's).
PINNED_SITES: tuple[PinnedSite, ...] = (
    # JobSpec / FileSpec: __init__'s `for attr in self._attributes`, pack's and __setstate__'s
    # `for i in range(len(self._attributes))` (JobSpec 379, 427, 479; FileSpec 85, 146, 166)
    PinnedSite("pandaserver/taskbuffer/JobSpec.py", "__init__", "1c1400b75f43", CLASS_ATTRIBUTES, "_attributes"),
    PinnedSite("pandaserver/taskbuffer/JobSpec.py", "pack", "157ab8ba641b", CLASS_ATTRIBUTES, "_attributes"),
    PinnedSite("pandaserver/taskbuffer/JobSpec.py", "__setstate__", "6049178c582e", CLASS_ATTRIBUTES, "_attributes"),
    PinnedSite("pandaserver/taskbuffer/FileSpec.py", "__init__", "1c1400b75f43", CLASS_ATTRIBUTES, "_attributes"),
    PinnedSite("pandaserver/taskbuffer/FileSpec.py", "pack", "157ab8ba641b", CLASS_ATTRIBUTES, "_attributes"),
    PinnedSite("pandaserver/taskbuffer/FileSpec.py", "__setstate__", "6049178c582e", CLASS_ATTRIBUTES,
               "_attributes"),  # fmt: skip
    # their __setattr__: `object.__setattr__(self, name, value)` (JobSpec 396, FileSpec 100)
    PinnedSite("pandaserver/taskbuffer/JobSpec.py", "__setattr__", "5457d6b5235b", STORE_HOOK),
    PinnedSite("pandaserver/taskbuffer/FileSpec.py", "__setattr__", "c2e93453b2c5", STORE_HOOK),
    # `for patt in [ErrorCode ... SWAP]: if attr.endswith(patt): setattr(jobSpec, attr, None)` (s 5137, 4559)
    PinnedSite("pandaserver/taskbuffer/db_proxy_mods/job_complex_module.py", "ppEventServiceJob", "b9b6fb595134",
               SUFFIX_GUARD),  # fmt: skip
    PinnedSite("pandaserver/taskbuffer/db_proxy_mods/task_event_module.py", "makeFakeCoJumbo", "b9b6fb595134",
               SUFFIX_GUARD),  # fmt: skip
    # installSC: `for sc, val in statusCodeMap.items(): setattr(cls, sc, val)` (Interaction.py 75)
    PinnedSite("pandajedi/jedicore/Interaction.py", "installSC", "3b079317227c", MODULE_DICT_KEYS, "statusCodeMap"),
)

#: The calls whose receiver's ``__dict__`` (or ``vars(x)``) they change.
_DICT_WRITES = frozenset({"update", "setdefault", "__setitem__", "pop", "popitem", "clear", "__delitem__"})


def statement_hash(stmt: ast.AST) -> str:
    """The hash a pinned statement is known by: its ``ast.dump`` (no line numbers), over this Python's ast.  Another
    Python may re-key a statement, which then is not pinned (it opens), never misread."""
    return hashlib.sha256(ast.dump(stmt).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class _Site:
    module: Module
    node: ast.AST
    name: Optional[str]
    receiver: Optional[ast.AST]
    owner: Optional[DefKey]
    form: str


class Pins:
    """The stores and pinned sites over the corpus's *trees*; *receivers* mypy's classes of the value at a Span,
    *span_of* a node's Span, *classes* the column-method census (``node``)."""

    def __init__(self, trees: Iterable[tuple[Module, ast.AST]], receivers: Callable[[Any], Any],
                 span_of: Callable[[Module, ast.AST], Any], classes: Any) -> None:  # fmt: skip
        self.trees = list(trees)
        self.receivers = receivers
        self.span_of = span_of
        self.classes = classes
        self._sites: Optional[list[_Site]] = None
        self._parents: dict[int, dict[int, ast.AST]] = {}
        self._done: dict[tuple[frozenset[DefKey], frozenset[str], str], tuple[list[str], int]] = {}
        self._string_sites: dict[str, list[str]] = {}

    def opening(self, name: str, classes: frozenset[DefKey], outside: frozenset[str]) -> tuple[list[str], int]:
        """The stores that may make an object of *classes* answer *name* otherwise (each ``path:line form: why``), and
        how many pinned sites were read and held."""
        key = (classes, outside, name)
        if key not in self._done:
            self._done[key] = self._opening(name, classes, outside)
        return self._done[key]

    def _opening(self, name: str, classes: frozenset[DefKey], outside: frozenset[str]) -> tuple[list[str], int]:
        out = [f"{at}: a string naming it (a lookup by a computed name may use it)" for at in self._strings(name)]
        pinned = 0
        for site in self._all_sites():
            at = f"{site.module.path}:{getattr(site.node, 'lineno', 0)} {site.form}"
            if site.name == name:
                out.append(f"{at}: stores {name}")
                continue
            if site.name is not None and site.name not in ("__class__", "__dict__"):
                continue
            related = self._related(site, classes, outside)
            if related is None:
                continue
            if site.name is not None:
                out.append(f"{at}: stores {site.name} on {related}")
                continue
            if site.form.startswith("call "):
                out.append(f"{at}: writes a __dict__ on {related}")
                continue
            why = self._pinned(site, name, classes)
            if why is None:
                pinned += 1
            else:
                out.append(f"{at}: a computed name on {related} ({why})")
        return out, pinned

    def _strings(self, value: str) -> list[str]:
        """Each string constant of the corpus equal to *value* (R1082 3): where a computed name -- ``getattr(x,
        name)(...)``, ``globals()[name]`` -- may come from.  A name built from pieces is the stated remainder."""
        if value not in self._string_sites:
            self._string_sites[value] = [f"{module.path}:{getattr(node, 'lineno', 0)}" for module, tree in self.trees
                                         for node in ast.walk(tree)
                                         if isinstance(node, ast.Constant) and node.value == value]  # fmt: skip
        return self._string_sites[value]

    # --- the sites ---

    def _all_sites(self) -> list[_Site]:
        if self._sites is None:
            found: list[_Site] = []
            for module, tree in self.trees:
                owners: dict[int, DefKey] = {}
                for top in getattr(tree, "body", []):
                    if isinstance(top, ast.ClassDef):
                        for one in ast.walk(top):
                            owners.setdefault(id(one), DefKey(module, top.name))
                for site in stores.store_sites(tree):
                    found.append(_Site(module, site.node, site.name, site.receiver, owners.get(id(site.node)),
                                       site.form))  # fmt: skip
                for node in ast.walk(tree):
                    receiver = _dict_write(node)
                    if receiver is not None:
                        found.append(_Site(module, node, None, receiver, owners.get(id(node)),
                                           f"call {type(node).__name__}"))  # fmt: skip
            self._sites = found
        return self._sites

    def _related(self, site: _Site, classes: frozenset[DefKey], outside: frozenset[str]) -> Optional[str]:
        """How the site's receiver may be an object of the set, or a class of it (R1081 A, B); None: it may not."""
        receiver, owner = site.receiver, site.owner
        if receiver is None:  # super().__setattr__: the method's class
            if owner is None or owner in classes:
                return f"super() in {owner.qualname if owner is not None else 'a class not read'}"
            return None
        if isinstance(receiver, ast.Name) and receiver.id in ("self", "cls") and owner is not None:
            return f"{receiver.id} of {owner.qualname}" if owner in classes else None
        try:
            answer = self.receivers(self.span_of(site.module, receiver))
        except Exception:  # noqa: BLE001 -- a span the types do not hold
            return "a receiver of no type"
        if not isinstance(answer, tuple) or not answer:
            return f"a receiver of no type ({getattr(answer, 'reason', answer)})"
        for one in answer:
            cls = getattr(one, "cls", one) if type(one).__name__ == "ClassObject" else one
            if isinstance(cls, DefKey):
                if cls in classes:
                    return f"{'the class' if cls is not one else 'an instance'} {cls.qualname}"
                continue
            fqname = getattr(cls, "fqname", None)
            if fqname is None or fqname == "builtins.object" or fqname in outside:
                return f"a receiver typed {fqname or cls!r}"
        return None

    # --- the pinned sites (R1081 C) ---

    def _pinned(self, site: _Site, name: str, classes: frozenset[DefKey]) -> Optional[str]:
        """None where the site is pinned and its facts hold for *name*, else why not."""
        parents = self._parents_of(site.module)
        chain: list[ast.AST] = []
        current = parents.get(id(site.node))
        func: Optional[ast.AST] = None
        while current is not None:
            if isinstance(current, ast.stmt):
                chain.append(current)
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = current
                break
            current = parents.get(id(current))
        if func is None:
            return "not in a function"
        hashes = {statement_hash(one): one for one in chain}
        for pin in PINNED_SITES:
            if pin.path == site.module.path and pin.function == func.name and pin.statement in hashes:  # type: ignore
                return self._facts(pin, hashes[pin.statement], site, name, classes)
        return "not a pinned site"

    def _facts(self, pin: PinnedSite, stmt: ast.AST, site: _Site, name: str, classes: frozenset[DefKey]
               ) -> Optional[str]:  # fmt: skip
        if pin.kind == STORE_HOOK:
            return None if site.owner is not None and site.owner in classes else "a store hook of no class of the set"
        if pin.kind == SUFFIX_GUARD:
            suffixes = _literal_strings(getattr(stmt, "iter", None))
            if suffixes is None:
                return "no literal suffixes"
            return f"{name} ends with a suffix" if any(name.endswith(one) for one in suffixes) else None
        if pin.kind == CLASS_ATTRIBUTES:
            return self._class_attributes(pin.bound, site, name, classes)
        if pin.kind == MODULE_DICT_KEYS:
            return self._module_dict_keys(pin.bound, site, name, stmt)
        return f"a kind not read ({pin.kind})"

    def _class_attributes(self, bound: str, site: _Site, name: str, classes: frozenset[DefKey]) -> Optional[str]:
        owner = site.owner
        node = self.classes.node(owner) if owner is not None else None
        if not isinstance(node, ast.ClassDef) or owner not in classes:
            return "its class is not of the set"
        bindings = [st for st in node.body if isinstance(st, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == bound for t in st.targets)]  # fmt: skip
        everywhere = [st for st in ast.walk(node) if isinstance(st, ast.stmt) and bound in _names_bound(st)]
        if len(bindings) != 1 or len(everywhere) != 1 or len(bindings[0].targets) != 1:
            return f"{bound} is not bound once in {owner.qualname}"  # type: ignore[union-attr]
        values = _literal_strings(bindings[0].value) if isinstance(bindings[0].value, ast.Tuple) else None
        if values is None:
            return f"{bound} is not a tuple literal of strings"  # a list may be changed through an alias (R1082 2)
        for other in classes - {owner}:
            body = self.classes.node(other)
            if not isinstance(body, ast.ClassDef) or any(
                    bound in _names_bound(st) for st in ast.walk(body) if isinstance(st, ast.stmt)):  # fmt: skip
                return f"{other.qualname} binds {bound}"
        if any(one.name == bound for one in self._all_sites()):
            return f"{bound} is stored"
        return f"{bound} holds {name}" if name in values else None

    def _module_dict_keys(self, bound: str, site: _Site, name: str, stmt: ast.AST) -> Optional[str]:
        """The module's dict literal *bound*: bound once at its module's top level, with string keys not holding
        *name*, and every other reference to it in the corpus the pinned statement's ``bound.items()`` (R1082 1: an
        alias, a call handed it, an import or an attribute read of it, a string naming it would reach the dict)."""
        tree = next((tree for module, tree in self.trees if module == site.module), None)
        tops = [st for st in getattr(tree, "body", []) if isinstance(st, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == bound for t in st.targets)]  # fmt: skip
        if len(tops) != 1 or len(tops[0].targets) != 1 or not isinstance(tops[0].value, ast.Dict):
            return f"{bound} is not bound once by a dict literal"
        keys = [one.value for one in tops[0].value.keys if isinstance(one, ast.Constant) and isinstance(one.value, str)]
        if len(keys) != len(tops[0].value.keys):
            return f"{bound} has a key that is not a string literal"
        target = tops[0].targets[0]
        parents = self._parents_of(site.module)
        allowed = {id(node) for node in ast.walk(stmt) if isinstance(node, ast.Name) and node.id == bound
                   and _items_receiver(node, parents)}  # fmt: skip
        for module, other in self.trees:
            for node in ast.walk(other):
                at = f"{module.path}:{getattr(node, 'lineno', 0)}"
                if isinstance(node, ast.Name) and node.id == bound and node is not target and id(node) not in allowed:
                    return f"{bound} is referenced at {at} other than by the pinned loop's {bound}.items()"
                if isinstance(node, ast.Attribute) and node.attr == bound:
                    return f"{bound} is read or stored as an attribute at {at}"
                if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                        bound in (alias.name.rsplit(".", 1)[-1], alias.asname) for alias in node.names):  # fmt: skip
                    return f"{bound} is imported at {at}"
                if isinstance(node, (ast.Global, ast.Nonlocal)) and bound in node.names:
                    return f"{bound} is declared global at {at}"
        if self._strings(bound):
            return f"a string names {bound} at {self._strings(bound)[0]}"
        if any(one.name == bound for one in self._all_sites()):
            return f"{bound} is stored as an attribute"
        return f"{bound} holds {name}" if name in keys else None

    def _parents_of(self, module: Module) -> dict[int, ast.AST]:
        key = id(module)
        if key not in self._parents:
            tree = next((tree for one, tree in self.trees if one == module), None)
            self._parents[key] = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)} \
                if tree is not None else {}  # fmt: skip
        return self._parents[key]


def _items_receiver(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether *node* is the receiver of a ``.items()`` call with no argument."""
    attribute = parents.get(id(node))
    call = parents.get(id(attribute)) if attribute is not None else None
    return (isinstance(attribute, ast.Attribute) and attribute.attr == "items" and isinstance(call, ast.Call)
            and call.func is attribute and not call.args and not call.keywords)  # fmt: skip


def _dict_write(node: ast.AST) -> Optional[ast.AST]:
    """The receiver whose ``__dict__`` *node* writes by a call or an item store on ``vars(x)``, else None."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _DICT_WRITES:
        return _dict_owner(node.func.value)
    if (isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Call)):  # fmt: skip
        return _dict_owner(node.value)
    return None


def _dict_owner(node: ast.AST) -> Optional[ast.AST]:
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return node.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars" and node.args:
        return node.args[0]
    return None


def _literal_strings(node: Optional[ast.AST]) -> Optional[list[str]]:
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    out = [one.value for one in node.elts if isinstance(one, ast.Constant) and isinstance(one.value, str)]
    return out if len(out) == len(node.elts) else None


def _names_bound(st: ast.stmt) -> set[str]:
    from bamboo.codemap.panda.columnmethods import _bound_names

    return _bound_names(st)


__all__ = ["CLASS_ATTRIBUTES", "MODULE_DICT_KEYS", "PINNED_SITES", "STORE_HOOK", "SUFFIX_GUARD", "PinnedSite", "Pins",
           "statement_hash"]
