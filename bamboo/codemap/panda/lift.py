"""The dynamic-lookup stop's lift for the PanDA build (M2a premise work, design d1 section 3, d2 sections 2-6), made
only with the build's switch on (``lift_premises``; off by default, R985).

It reads the census (core.lookups) over the corpus and the files it walks past, binds each site (core.bounds) by the
repo's bound table (``lookup_bounds.json``, beside this module), the premise facts the build is handed, the section
checks (panda.premisechecks) and group C's store rule on mypy's types, and makes the view's
:class:`~core.view.Lift`: the whole stop while any site is unbound, else the stop put back only on the ``__init__``
each bound class resolves to.
Its report says, first, each class-ish store's receiver typing, the unknown ones apart (R999): one unknown-typed
store unbinds every group C site."""

from __future__ import annotations

import ast
import logging
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

from bamboo.codemap.core import bounds as B
from bamboo.codemap.core import lookups as L
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, base_name, span_of
from bamboo.codemap.core.keys import DefKey, Module, OutsideType
from bamboo.codemap.core.models import KEYS_SCHEMA
from bamboo.codemap.core.types_mypy import NONE_TYPE, ClassObject, Types, Unknown
from bamboo.codemap.core.view import INIT_DYNAMIC, Lift, Sites
from bamboo.codemap.panda import premisechecks

logger = logging.getLogger(__name__)

#: The keys schema a build with the switch on writes into its dump (R1003 4), until the lift-on commit: a version no
#: reader declares, so a lifted dump (lists turned complete, no premise-facts stamp yet) is refused, not read as an
#: unlifted one.  models.KEYS_SCHEMA itself stays as it is.
PROBE_KEYS_SCHEMA = f"{KEYS_SCHEMA}-lift-probe"

#: The repo's bound table (design d2 section 3).
TABLE = Path(__file__).parent / "lookup_bounds.json"
_TYPE = OutsideType("builtins.type")
_OBJECT = OutsideType("builtins.object")
#: Receiver types whose instances need not carry them in their MRO -- protocols (structural), and ABCs (a class may be
#: registered, or match a __subclasshook__): a receiver typed so is not bounded, as a bare object is (R1010 2).
_STRUCTURAL_HEADS = ("collections.abc.", "numbers.", "typing.", "typing_extensions.", "_collections_abc.")
_STRUCTURAL = frozenset({"os.PathLike", "abc.ABC", "typing.Protocol", "typing_extensions.Protocol"})
#: Classes in a receiver's set that hold no outside code's state: ``object`` (every MRO's last) and ``None`` (an
#: Optional receiver's other value: getattr on it yields None's own attributes, never a corpus class).
_NOT_OUTSIDE = frozenset({_OBJECT, NONE_TYPE})


def _types(read: Any) -> B.Types:
    """mypy's receivers as the store rule reads them: a class object as its class; None where unknown."""
    if isinstance(read, Unknown):
        return None
    return frozenset(one.cls if isinstance(one, ClassObject) else one for one in read)


def _receiver(call: ast.Call, scope: L._Scope) -> Optional[ast.AST]:
    """The receiver expression of a getattr-form call: ``getattr(x, n)`` / ``inspect.getattr_static(x, n)`` /
    ``object.__getattribute__(x, n)``: x; ``x.__getattribute__(n)``: x; attrgetter / methodcaller: none."""
    dotted = L._dotted(call.func, scope) or ""
    if dotted in L._GETATTRS:
        return call.args[0] if dotted.rsplit(".", 1)[-1] in ("getattr", "getattr_static") and call.args else None
    if isinstance(call.func, ast.Attribute) and call.func.attr == "__getattribute__":
        if isinstance(call.func.value, ast.Name) and call.func.value.id == "object":
            return call.args[0] if call.args else None
        return call.func.value
    return None


class _Classes:
    """The corpus's classes by name and node, their MROs by mypy, and each class's subclasses."""

    def __init__(self, index: DefIndex, typed: Types, past: Iterable[tuple[Module, ast.Module]] = ()) -> None:
        #: The classes of the files the corpus walks past, by (path, name): they exist, but the index holds no
        #: ``__init__`` of theirs, so no list is stopped or lifted for them.
        self.past = {(module.path, node.name) for module, tree in past for node in tree.body
                     if isinstance(node, ast.ClassDef)}  # fmt: skip
        self.by_name: dict[str, list[DefKey]] = {}
        self.nodes: dict[DefKey, ast.ClassDef] = {}
        for tree in index.trees.values():
            for node in ast.walk(tree):
                key = getattr(node, KEY_ATTRIBUTE, None) if isinstance(node, ast.ClassDef) else None
                if isinstance(node, ast.ClassDef) and isinstance(key, DefKey):
                    self.by_name.setdefault(node.name, []).append(key)
                    self.nodes[key] = node
        self.typed = typed
        #: Each class's corpus subclasses -- below a corpus class, and below an outside one too (R1008 2: a receiver
        #: typed as Thread or Logger may be a corpus subclass, whose stores then count).
        self.below: dict[Hashable, set[DefKey]] = {}
        for key in self.nodes:
            mro = typed.mro(key)
            for up in mro if not isinstance(mro, Unknown) else ():
                if isinstance(up, (DefKey, OutsideType)) and up != key:
                    self.below.setdefault(up, set()).add(key)

    def related(self, types: frozenset[Hashable]) -> Optional[tuple[frozenset[Hashable], bool]]:
        """The classes an object typed as one of *types* may share a store with: the MRO of each type and of each
        corpus class below it -- so a subclass's other bases are in (R1010 2: a store typed S lands on objects of S's
        subclasses, and meets a site typed T whenever S and T share one) -- and whether any is outside (other than
        ``object`` and ``None``).  None where a class's MRO is unread, or where the receiver is typed bare ``object``
        (R1008 2) or by a protocol or an ABC, whose instances need not carry it in their MRO (R1010 2)."""
        found: set[Hashable] = set()
        outside = False
        if _OBJECT in types or any(self.structural(one) for one in types):
            return None
        for one in types:
            tops: list[Hashable] = [one, *sorted(self.below.get(one, set()), key=repr)]
            for cls in tops:
                if not isinstance(cls, DefKey):
                    found.add(cls)
                    outside = outside or cls not in _NOT_OUTSIDE
                    continue
                mro = self.typed.mro(cls)
                if isinstance(mro, Unknown) or any(isinstance(up, Unknown) for up in mro):
                    return None
                for up in mro:
                    found.add(up)
                    outside = outside or (isinstance(up, OutsideType) and up not in _NOT_OUTSIDE)
        return frozenset(found), outside

    def structural(self, one: Hashable) -> bool:
        """Whether a receiver type is a protocol or an ABC, so its instances need not carry it: a corpus class mypy
        reads as a protocol or with an ABCMeta metaclass (Types.structural), one whose MRO holds such an outside type,
        or an outside type under collections.abc / numbers / typing, abc.ABC or os.PathLike."""
        if isinstance(one, OutsideType):
            return one.fqname in _STRUCTURAL or one.fqname.startswith(_STRUCTURAL_HEADS)
        if isinstance(one, DefKey):
            if one in getattr(self.typed, "structural", frozenset()):  # is_protocol / ABCMeta (R1012 1)
                return True
            mro = self.typed.mro(one)
            return not isinstance(mro, Unknown) and any(isinstance(up, OutsideType) and self.structural(up)
                                                        for up in mro)  # fmt: skip
        return False

    def metaclass(self, key: Any) -> bool:
        mro = self.typed.mro(key) if isinstance(key, DefKey) else ()
        return not isinstance(mro, Unknown) and _TYPE in mro

    def exists(self, name: str) -> bool:
        """Whether ``module.path:Class`` names a class at all: a corpus class, or one of a file the corpus walks past
        (it has no list, so nothing is put back for it, but naming it is no silent drop)."""
        module, _sep, cls = name.partition(":")
        path = module.replace(".", "/")
        return self.resolves(name) is not None or any((one, cls) in self.past
                                                      for one in (f"{path}.py", f"{path}/__init__.py"))  # fmt: skip

    def resolves(self, name: str) -> Optional[DefKey]:
        """``module.path:Class`` as a corpus class key, else None."""
        module, _sep, cls = name.partition(":")
        path = module.replace(".", "/")
        for key in self.by_name.get(cls.rsplit(".", 1)[-1], ()):
            if key.qualname == cls and key.module.path in (f"{path}.py", f"{path}/__init__.py"):
                return key
        return None

    def inits(self, key: DefKey, records: Mapping[DefKey, Any]) -> set[DefKey]:
        """The ``__init__`` *key*'s construction resolves to, upward by base names (as core.view's)."""
        found: set[DefKey] = set()
        todo, seen = [key], set()
        while todo:
            one = todo.pop()
            if one in seen:
                continue
            seen.add(one)
            init = DefKey(one.module, f"{one.qualname}.__init__")
            if init in records:
                found.add(init)
                continue
            for base in self.nodes[one].bases:
                todo.extend(self.by_name.get(base_name(base), ()))
        return found


def build_lift(index: DefIndex, past_trees: Iterable[tuple[Module, ast.Module]], typed: Types, sites: Sites,
               premise_facts: Optional[Path], table_path: Path = TABLE) -> tuple[Lift, dict[str, Any]]:  # fmt: skip
    """The lift and its report (design d2 sections 5-7)."""
    past = list(past_trees)
    census = L.census(index.trees, past)
    modules = {module.path: module for module in (*index.trees, *(module for module, _tree in past))}
    trees = {module.path: tree for module, tree in (*index.trees.items(), *past)}
    table = B.read_table(table_path)
    facts = B.read_premise_facts(premise_facts) if premise_facts is not None else None
    classes = _Classes(index, typed, past)

    def type_of(path: str, node: ast.AST) -> B.Types:
        return _types(typed.receiver_classes(span_of(modules[path], node)))

    def classish_of(path: str, node: ast.AST) -> Optional[bool]:
        return B.classish_type(typed.receiver_classes(span_of(modules[path], node)), typed.metaclasses,
                               classes.metaclass)  # fmt: skip

    def self_types(path: str, node: ast.AST) -> B.Types:
        key = getattr(node, KEY_ATTRIBUTE, None)
        return frozenset({key}) if isinstance(key, DefKey) else None

    def receiver_of(site: L.LookupSite) -> B.Types:
        tree = trees[site.module.path]
        scope = L._Scope(L._imports(tree))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and node.lineno == site.line
                 and (L._call_form(node, set(), scope) or ("",))[0] == L.GETATTR]  # fmt: skip
        found = [_receiver(one, scope) for one in calls]
        if len(found) != 1 or found[0] is None:
            return None  # none, or two on one line: unknown, fail-closed
        return type_of(site.module.path, found[0])

    corpus_classes = set(classes.by_name)
    census_lines = {(one.module.path, one.line) for one in census.sites}
    stores = B.classish_stores(trees, corpus_classes, census_lines, type_of, classish_of, self_types)
    outside_holds = facts is not None and B.OUTSIDE_HOLDS in facts.premises
    rule = B.StoreRule(receiver_of, classes.related, stores, outside_holds)
    bound, unbound = B.bind(census, trees, table, facts, resolves=classes.exists,
                            checks=premisechecks.checks(trees), group_c=rule)  # fmt: skip
    report: dict[str, Any] = {
        "class-ish stores": len(stores),
        "class-ish stores on an unknown receiver": [f"{one.module}:{one.line} ({one.why})" for one in stores
                                                    if one.receiver is None],  # fmt: skip
        "class-ish stores typed": [f"{one.module}:{one.line} ({one.why}) on {sorted(map(str, one.receiver))}"
                                   for one in stores if one.receiver is not None],  # fmt: skip
        "census": len(census.sites), "unread": list(census.unread),
        "bound": dict(Counter(one.kind for one in bound)),
        "unbound": dict(Counter(one.cause.split(" at ")[0] for one in unbound)),
        "unbound sites": [f"{one.site.site if one.site else ''} ({one.cause})" for one in unbound],
        "table": (table.name, table.sha256), "premise facts": (facts.name, facts.sha256) if facts else None,
    }
    premises = tuple(sorted({one.premise for one in bound if one.premise}))
    if unbound:
        listed = ", ".join(sorted(f"{one.site.site if one.site else ''} ({one.cause})" for one in unbound))
        return Lift(f"{INIT_DYNAMIC}: unbound {listed}", {}, premises), report
    put_back: dict[DefKey, list[str]] = {}
    for one in bound:
        for name in one.classes:
            key = classes.resolves(name)
            for init in classes.inits(key, index.records) if key is not None else ():
                premise = f", premise {one.premise}" if one.premise else ""
                stop = f"{INIT_DYNAMIC}: {one.site.site} ({one.kind}{premise})"
                if stop not in put_back.setdefault(init, []):
                    put_back[init].append(stop)
    report["inits put back"] = len(put_back)
    return Lift("", {key: tuple(stops) for key, stops in put_back.items()}, premises), report


def log_report(report: Mapping[str, Any]) -> None:
    """The report in the build's log, its first line the class-ish stores' receiver typing (R999)."""
    logger.info("PandaCodeMapPlugin: lift: class-ish stores %d, on an unknown receiver %d: %s",
                report["class-ish stores"], len(report["class-ish stores on an unknown receiver"]),
                "; ".join(report["class-ish stores on an unknown receiver"]))  # fmt: skip
    for one in report["class-ish stores typed"]:
        logger.info("PandaCodeMapPlugin: lift: class-ish store %s", one)
    logger.info("PandaCodeMapPlugin: lift: census %d, unread %s, bound %s, unbound %s, inits put back %s",
                report["census"], report["unread"], report["bound"], report["unbound"],
                report.get("inits put back"))  # fmt: skip
    for one in report["unbound sites"]:
        logger.info("PandaCodeMapPlugin: lift: unbound %s", one)
