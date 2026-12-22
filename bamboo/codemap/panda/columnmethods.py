"""The spec classes' column methods, read by a census (spec v0.45, 11.1, the column-method rule; the map's M2 design
3.1).

A class with columns keeps its data as class constants -- ``_attributes`` (or ``attributes``, or the SpecBase family's
``attributes = tuple([attr.attribute for attr in attributes_with_types])``), ``_seqAttrMap`` -- and builds its SQL
text in a few methods: ``columnNames``, ``bindValuesExpression``, ``bindUpdateChangesExpression`` (and one
``bindUpdateExpression``).  The methods differ
by class in a dozen ways (a prefix, ``withMod``, ``useSeq`` and its default, a copy's defaults, a trailing blank, ...),
so each body this census has read is known by its hash (:func:`body_hash`), with what it does as a :class:`Shape`.

The texts reader asks :meth:`ColumnMethods.known_call` at every call it renders (the renderings' ``known_call`` hook,
as for the IN-list helper).  A call of a known body, on classes whose constants the census reads, with arguments it
can read, is answered with a Template built from the class's own constants, read from the source each build:

- a column list or a ``VALUES(...)`` as literal text;
- a sequence's position as a hole ("a DB-assigned value": the body writes the sequence's text, or NULL where the
  backend is mysql; neither backend is assumed, spec v0.45);
- the changed columns of ``bindUpdateChangesExpression`` as a Repeat over the class's columns, one pass at least
  (which columns changed is runtime state; an empty change set writes no SET, zero passes are not represented);
- a copy's ``defaultVales`` the census cannot read as a hole at each position it may take, or over the whole list
  where ``skipDefaultAttr`` drops an unknown set.

Anything else gets no answer, and the renderings walk the body as before: a body the table lacks (a new PanDA
version), arguments not constant, a receiver class not known, a method overridden in a corpus subclass the call may
run as, or receivers whose answers differ.  Before this, the renderings walked every such body; at the
JEDI_Dataset_Contents copy (three columnNames parts in one text) that walk took about 225-250 s a build (M2 step 0).
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from bamboo.codemap.core import expr as E
from bamboo.codemap.core import texts as T
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.keys import DefKey, Span
from bamboo.codemap.panda import stores

#: The methods whose text the census answers.
TEXT_METHODS = ("columnNames", "bindValuesExpression", "bindUpdateChangesExpression", "bindUpdateExpression")
#: A hole where a sequence's value goes: the body writes the sequence's text, or NULL on mysql (spec v0.45: neither).
DB_ASSIGNED = "a DB-assigned value: the sequence's next value, or NULL for an auto-increment column"
#: A hole where a copy's defaults may stand at a position the census cannot read.
COPY_DEFAULT = "the column, or a default the copy writes in its place (defaultVales not read)"
#: A hole for a whole list the census cannot read (skipDefaultAttr over defaults it does not know).
COPY_COLUMNS = "the columns a copy keeps once its defaults are dropped (defaultVales not read)"
#: Methods a call's targets may also name besides the method: the attribute lookup the class overrides.
_LOOKUP = ("__getattribute__", "__getattr__")
#: The value transforms a known valuesMap or __setattr__ body applies (M2 step 4 1b, R817 / R818 / R825), a closed
#: list: "NULL" -> 0 for a ``_zeroAttrs`` name, else None; None -> 0 for a ``_zeroAttrs`` name; ``val[:n]`` for a
#: ``_limitLength`` name.  Any other change of the value keeps a body out of the table.
NULL_SENTINEL = "null-sentinel"
NONE_TO_ZERO = "none-to-zero"
TRUNCATE = "truncate"
#: A get-time transform (R835 1): ``__getattribute__`` returns "NULL" for an attribute holding None.
NONE_TO_NULL = "none-to-null"
#: The methods whose bodies decide what a valuesMap flush carries (1b): a class below the store's owner that resolves
#: one of them to another body makes the owner's read not known (R835 2).
CARRY_METHODS = ("valuesMap", "__setattr__", "__getattribute__", "_orig_setattr")


def body_hash(func: ast.FunctionDef, class_name: str) -> str:
    """The hash a method body is known by: its def re-parsed from its text (decorators and signature included), its
    docstring dropped, its own class's name read as ``CLS``.  Hashed over this Python's ``ast.dump``: another Python
    may re-key a body, which then is unknown (no answer), never misread."""
    node = ast.parse(ast.unparse(func)).body[0]
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
        node.body = node.body[1:] or [ast.Pass()]
    for one in ast.walk(node):
        if isinstance(one, ast.Name) and one.id == class_name:
            one.id = "CLS"
    return hashlib.sha256(ast.dump(node, annotate_fields=False).encode()).hexdigest()[:8]


@dataclass(frozen=True)
class Shape:
    """What a known body writes, by its knobs.  ``source``: the class constant its columns come from.  ``prefix``:
    takes a prefix (positional or keyword) put before each column with a dot.  ``with_mod``: takes ``withMod``, which
    adds ``modificationTime``.  ``seq``: the default of its ``useSeq`` (None: no sequence form).  ``defaults``: takes a
    copy's ``defaultVales`` / ``skipDefaultAttr``.  ``changed``: writes only the changed columns (a Repeat).
    ``trailing``: the text it writes after the list."""

    method: str
    source: str
    prefix: bool = False
    with_mod: bool = False
    seq: Optional[bool] = None
    defaults: bool = False
    changed: bool = False
    trailing: str = ""
    #: valuesMap (1b): useSeq skips the ``_seqAttrMap`` keys; onlyChanged skips attributes outside ``_changedAttrs``;
    #: the constant set whose attributes it writes as a constant, and that constant; the transforms in body order.
    skip_seq: bool = False
    skip_unchanged: bool = False
    override: Optional[tuple[str, Any]] = None
    transforms: tuple[str, ...] = ()
    #: __setattr__ / _orig_setattr (1b): stores the value as given (after *transforms*, set-time ones from the closed
    #: list); the constant set kept out of the changed set; the helper it stores through, itself in the table.
    stores_given: bool = False
    excluded: Optional[str] = None
    via: Optional[str] = None


#: The __getattribute__ bodies read as returning what object.__getattribute__ found unless it is None (then "NULL"):
#: a bound method, never None, is returned as found (R1079 P2).  JobSpec (pandaserver/taskbuffer/JobSpec.py 389 on
#: pin s) and FileSpec (FileSpec.py 93), pins s and j alike: ``ret = object.__getattribute__(self, name); if ret is
#: None: return "NULL"; return ret``.
TRANSPARENT_GETATTRIBUTE = frozenset({"b78e1142"})

#: The bodies read (pins s and j are the same, M2 walk 16 / 18), by (method, body hash), with the classes seen.
KNOWN: dict[tuple[str, str], Shape] = {
    # columnNames
    ("columnNames", "3658c41e"): Shape("columnNames", "_attributes"),  # DatasetSpec, JobSpec
    ("columnNames", "e5d83ccf"): Shape("columnNames", "_attributes", prefix=True),  # JediDatasetSpec, WorkerSpec
    ("columnNames", "75be9205"): Shape("columnNames", "attributes", prefix=True),  # SpecBase
    ("columnNames", "89d4d3df"): Shape("columnNames", "_attributes", with_mod=True),  # FileSpec
    ("columnNames", "d056e0a7"): Shape("columnNames", "_attributes"),  # HarvesterMetricsSpec
    ("columnNames", "3c5d8947"): Shape("columnNames", "attributes", prefix=True),  # JediCacheSpec
    ("columnNames", "b616c581"): Shape("columnNames", "_attributes", seq=False, defaults=True),  # JediFileSpec
    ("columnNames", "ac1d359d"): Shape("columnNames", "attributes", prefix=True),  # JediTaskSpec
    # bindValuesExpression
    ("bindValuesExpression", "698a96fe"): Shape("bindValuesExpression", "_attributes"),  # Dataset/HarvesterMetrics/Worker
    ("bindValuesExpression", "68b99567"): Shape("bindValuesExpression", "_attributes", seq=True),  # JediDataset/JediFile
    ("bindValuesExpression", "793d83c7"): Shape("bindValuesExpression", "attributes", seq=True, trailing=" "),  # SpecBase
    ("bindValuesExpression", "bb6ca0c4"): Shape("bindValuesExpression", "_attributes", with_mod=True, seq=False),  # File
    ("bindValuesExpression", "4a5c57e6"): Shape("bindValuesExpression", "attributes"),  # JediCacheSpec
    ("bindValuesExpression", "3caff2b7"): Shape("bindValuesExpression", "attributes", seq=True),  # JediTaskSpec
    ("bindValuesExpression", "8a8a4a9d"): Shape("bindValuesExpression", "_attributes", seq=False),  # JobSpec
    # bindUpdateChangesExpression
    ("bindUpdateChangesExpression", "bc7aa485"): Shape("bindUpdateChangesExpression", "_attributes", changed=True,
                                                       trailing=" "),  # File/JediDataset/JediFile/Job  # fmt: skip
    ("bindUpdateChangesExpression", "2ed9a8fc"): Shape("bindUpdateChangesExpression", "_attributes",
                                                       changed=True),  # HarvesterMetrics/Worker  # fmt: skip
    ("bindUpdateChangesExpression", "cee4938d"): Shape("bindUpdateChangesExpression", "attributes", changed=True,
                                                       trailing=" "),  # SpecBase  # fmt: skip
    ("bindUpdateChangesExpression", "36a961e5"): Shape("bindUpdateChangesExpression", "attributes"),  # JediCacheSpec
    ("bindUpdateChangesExpression", "0f8fbe39"): Shape("bindUpdateChangesExpression", "attributes", changed=True,
                                                       trailing=" "),  # JediTaskSpec  # fmt: skip
    # bindUpdateExpression: every column of the class (M3 row 3; updateDataset's, the one the corpus calls)
    ("bindUpdateExpression", "852adccf"): Shape("bindUpdateExpression", "_attributes"),  # DatasetSpec
    # valuesMap (1b): what a flush carries -- skips, the override, the value transforms in body order
    ("valuesMap", "97ae2821"): Shape("valuesMap", "_attributes", skip_seq=True, skip_unchanged=True,
                                     override=("_suppAttrs", None), transforms=(NULL_SENTINEL, TRUNCATE)),  # JobSpec
    ("valuesMap", "2f7f25a6"): Shape("valuesMap", "_attributes", skip_seq=True, skip_unchanged=True,
                                     transforms=(NULL_SENTINEL,)),  # FileSpec
    ("valuesMap", "a2060327"): Shape("valuesMap", "_attributes", transforms=(NULL_SENTINEL,)),  # DatasetSpec
    ("valuesMap", "b29374b2"): Shape("valuesMap", "attributes", skip_seq=True, skip_unchanged=True,
                                     transforms=(NONE_TO_ZERO, TRUNCATE)),  # JediTaskSpec
    ("valuesMap", "426161e5"): Shape("valuesMap", "_attributes", skip_seq=True, skip_unchanged=True,
                                     transforms=(NONE_TO_ZERO,)),  # JediDatasetSpec, JediFileSpec
    ("valuesMap", "08596019"): Shape("valuesMap", "attributes", skip_seq=True, skip_unchanged=True,
                                     transforms=(NONE_TO_ZERO,)),  # SpecBase
    ("valuesMap", "baf8e4b7"): Shape("valuesMap", "_attributes", skip_unchanged=True,
                                     transforms=(NONE_TO_ZERO,)),  # HarvesterMetricsSpec, WorkerSpec
    ("valuesMap", "387c96c0"): Shape("valuesMap", "attributes"),  # JediCacheSpec
    # __setattr__ (1b): stores the value as given, or after a listed set-time transform; what it keeps out of the
    # changed set.  Not here: HarvesterMetricsSpec / WorkerSpec (a 'datetime/' string parsed, _limitValue's cap).
    ("__setattr__", "a65687c2"): Shape("__setattr__", "", stores_given=True, excluded="_suppAttrs"),  # JobSpec
    ("__setattr__", "3dcb0084"): Shape("__setattr__", "", stores_given=True),  # FileSpec, JediFileSpec
    ("__setattr__", "3df3ca83"): Shape("__setattr__", "", stores_given=True),  # JediDatasetSpec
    ("__setattr__", "75ca6998"): Shape("__setattr__", "", stores_given=True,
                                       transforms=(TRUNCATE,)),  # JediTaskSpec: cut by _limitLength at set (R826)
    ("__setattr__", "796d6257"): Shape("__setattr__", "", stores_given=True, via="_orig_setattr"),  # SpecBase
    ("_orig_setattr", "1fe4ca90"): Shape("_orig_setattr", "", stores_given=True),  # SpecBase: super().__setattr__
    # __getattribute__ (R835 1): None read as "NULL" -- valuesMap's getattr(self, attr) reads through it
    ("__getattribute__", "b78e1142"): Shape("__getattribute__", "", transforms=(NONE_TO_NULL,)),  # Dataset/File/Job
}


class _Unread(Exception):
    """A constant or argument the census does not read: no answer."""


@dataclass(frozen=True)
class ValuesMapRead:
    """What a class's valuesMap carries (M2 step 4 1b; spec v0.45's flush rule, R814 / R815 / R824 - R826), read from
    its known body and the class's constants: *columns* the attributes it iterates; *seq* those useSeq skips;
    *skip_unchanged* whether onlyChanged skips attributes outside the changed set; *overridden* those it writes as a
    constant; *zero* / *limit* the knobs its transforms read; *transforms* the valuesMap body's, in body order;
    *params* / *defaults* its flags' positions and defaults; *excluded* what __setattr__ keeps out of the changed set
    and *set_transforms* what it applies at set time -- None / () with *stores_given* False where __setattr__'s body
    (or its helper) is not in the table; *get_transforms* what __getattribute__ applies when valuesMap reads A, with
    *gets_given* False where its body is not in the table (R835 1)."""

    columns: frozenset[str]
    seq: frozenset[str]
    skip_unchanged: bool
    overridden: frozenset[str]
    zero: frozenset[str]
    limit: tuple[tuple[str, int], ...]
    transforms: tuple[str, ...]
    params: tuple[str, ...]
    defaults: tuple[tuple[str, Any], ...]
    excluded: Optional[frozenset[str]]
    set_transforms: tuple[str, ...]
    stores_given: bool
    get_transforms: tuple[str, ...] = ()
    gets_given: bool = True

    def value_of(self, attr: str) -> tuple[str, ...]:
        """The transforms applying to *attr*'s value on its way into the map -- set-time, then get-time, then the
        valuesMap body's, each list in body order (R826 / R835): "none-to-null", "null-sentinel:zero" / ":none",
        "none-to-zero", "truncate:<n>"; empty: as stored."""
        limit = dict(self.limit)
        out = []
        for kind in (*self.set_transforms, *self.get_transforms, *self.transforms):
            if kind == NONE_TO_NULL:
                out.append(NONE_TO_NULL)
            elif kind == NULL_SENTINEL:
                out.append(f"{NULL_SENTINEL}:{'zero' if attr in self.zero else 'none'}")
            elif kind == NONE_TO_ZERO and attr in self.zero:
                out.append(NONE_TO_ZERO)
            elif kind == TRUNCATE and attr in limit:
                out.append(f"{TRUNCATE}:{limit[attr]}")
        return tuple(out)


def flush_kinds(read: Optional["ValuesMapRead"], attr: str) -> tuple[tuple[str, ...], Optional[str]]:
    """What a valuesMap flush does to *attr*'s value on its way to the column, as persisted reads it (1b): its kinds
    in order (:meth:`ValuesMapRead.value_of`; empty: as stored), or why they are not read -- "no values-map read",
    "__setattr__ not known", "__getattribute__ not known" (R851 / R879)."""
    if read is None:
        return (), "no values-map read"
    if not read.stores_given:
        return (), "__setattr__ not known"
    if not read.gets_given:
        return (), "__getattribute__ not known"
    return read.value_of(attr), None


def apply_kinds(value: object, kinds: Sequence[str]) -> tuple[object, bool]:
    """*value* after *kinds* in order, as the class's methods change it: "none-to-null" None -> "NULL";
    "null-sentinel:zero" / ":none" "NULL" -> 0 / None; "none-to-zero" None -> 0; "truncate:<n>" a str cut at n.
    False where a kind is not one of those (the caller reads the value as not known)."""
    for kind in kinds:
        if kind == NONE_TO_NULL:
            value = "NULL" if value is None else value
        elif kind == f"{NULL_SENTINEL}:zero":
            value = 0 if value == "NULL" else value
        elif kind == f"{NULL_SENTINEL}:none":
            value = None if value == "NULL" else value
        elif kind == NONE_TO_ZERO:
            value = 0 if value is None else value
        elif kind.startswith(f"{TRUNCATE}:") and kind.split(":", 1)[1].isdigit():
            value = value[: int(kind.split(":", 1)[1])] if isinstance(value, str) else value
        else:
            return value, False
    return value, True


@dataclass(frozen=True)
class _Columns:
    names: tuple[str, ...]
    seq: frozenset[str]


class ColumnMethods:
    """The census over one build's classes.  *node_of* gives a def's or class's node (FlowView.node_of); *tree_of* a
    module's tree; *classes* the corpus's classes by name (one DefKey a name, names two classes share left out);
    *targets* a call site's ``(def, runs_as)`` pairs (the CallSite records); *order* a class's method resolution order
    as core.bases reads it, by what each base clause names where it stands (R1711 3) -- without it the census's own, by
    the bases' last names."""

    def __init__(
        self,
        node_of: Callable[[DefKey], ast.AST],
        tree_of: Callable[[Any], Optional[ast.Module]],
        classes: dict[str, DefKey],
        targets: Callable[[Any], Sequence[tuple[DefKey, tuple[DefKey, ...]]]],
        trees: Optional[dict[Any, ast.Module]] = None,
        types: Optional[Callable[[Span], Any]] = None,
        order: Optional[Callable[[DefKey], Optional[Sequence[DefKey]]]] = None,
    ) -> None:
        self._node_of = node_of
        self._order = order
        self._tree_of = tree_of
        self._classes = classes
        self._targets = targets
        self._trees = trees or {}
        self._types = types
        self._columns: dict[DefKey, Optional[_Columns]] = {}
        self._stores: Optional[dict[str, list[Optional[frozenset[DefKey]]]]] = None
        self._read_only: dict[str, bool] = {}
        self._values_maps: dict[DefKey, Optional[ValuesMapRead]] = {}
        self._mros: dict[DefKey, Optional[list[DefKey]]] = {}
        self._all_classes: Optional[list[DefKey]] = None
        self._nested_classes: Optional[list[ast.ClassDef]] = None
        #: the calls answered whose text names only the columns the object changed (``changed``): each literal of the
        #: text carries its call's Span
        self.changed_at: set[Span] = set()

    # --- the hook ---

    def known_call(self, node: E.Call) -> Optional[T.SqlTemplate]:
        """The Template a call of a known column method writes, or None (see the module)."""
        func = node.func
        if not isinstance(func, E.Attribute) or func.attr not in TEXT_METHODS or node.site is None:
            return None
        method = func.attr
        defs = {def_ for def_, _runs in self._targets(node.site) if def_.qualname.rsplit(".", 1)[-1] not in _LOOKUP}
        if len(defs) != 1:
            return None
        (target,) = defs
        if target.qualname.rsplit(".", 1)[-1] != method:
            return None
        receivers = self._receivers(node, target)
        if not receivers:
            return None
        answers = []
        for cls in receivers:
            if self._resolve(cls, method) != target:
                return None  # a corpus class the call may run as overrides the method, or it does not resolve
            answer = self._answer(node, target, cls, method)
            if answer is None:
                return None
            answers.append(answer)
        first = T.reading(answers[0]).text
        if any(T.reading(one).text != first for one in answers[1:]):
            return None
        return answers[0]

    def _receivers(self, node: E.Call, target: DefKey) -> list[DefKey]:
        """The classes the call runs the method as: a class read off its name (``JobSpec.columnNames()``: the Name's
        ref, or the corpus's one class of that name), kept only where the method resolves on it to the call's own
        target; else the CallSite records' runs_as for an instance."""
        func = node.func
        assert isinstance(func, E.Attribute)
        value = func.value
        if isinstance(value, E.Name):
            named = value.ref if isinstance(value.ref, DefKey) else self._classes.get(value.id)
            if named is not None and isinstance(self._node_or_none(named), ast.ClassDef):
                return [named] if self._resolve(named, func.attr) == target else []
        found: list[DefKey] = []
        for def_, runs in self._targets(node.site):
            if def_ == target:
                found.extend(one for one in runs if one not in found)
        return found

    # --- classes ---

    def _node_or_none(self, def_: DefKey) -> Optional[ast.AST]:
        try:
            return self._node_of(def_)
        except Exception:  # noqa: BLE001 -- a key the view does not hold
            return None

    def _bases(self, cls: DefKey) -> Optional[list[DefKey]]:
        node = self._node_or_none(cls)
        if not isinstance(node, ast.ClassDef):
            return None
        found = []
        for base in node.bases:
            name = ast.unparse(base).rsplit(".", 1)[-1]
            if name == "object":
                continue
            key = self._classes.get(name)
            if key is None:
                return None  # a base outside the corpus, or a name two classes share
            found.append(key)
        return found

    def mro(self, cls: DefKey) -> Optional[list[DefKey]]:
        """*cls*'s method resolution order over the corpus's classes (C3), or None where a base does not resolve."""
        if cls not in self._mros:
            read = self._order(cls) if self._order is not None else self._mro(cls, ())
            self._mros[cls] = list(read) if read is not None else None
        held = self._mros[cls]
        return list(held) if held is not None else None

    def _mro(self, cls: DefKey, seen: tuple[DefKey, ...]) -> Optional[list[DefKey]]:
        if cls in seen:
            return None
        bases = self._bases(cls)
        if bases is None:
            return None
        lines = []
        for base in bases:
            line = self._mro(base, (*seen, cls))
            if line is None:
                return None
            lines.append(list(line))
        lines.append(list(bases))
        merged = [cls]
        while any(lines):
            for line in lines:
                if line and not any(line[0] in other[1:] for other in lines):
                    head = line[0]
                    break
            else:
                return None
            merged.append(head)
            lines = [[one for one in line if one != head] for line in lines]
        return merged

    def _resolve(self, cls: DefKey, method: str) -> Optional[DefKey]:
        """The def *method* runs as on *cls*: the first class of its MRO defining it."""
        order = self.mro(cls)
        if order is None:
            return None
        for one in order:
            node = self._node_or_none(one)
            if isinstance(node, ast.ClassDef) and any(
                isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == method for st in node.body
            ):
                return DefKey(one.module, f"{one.qualname}.{method}")
        return None

    def _constant(self, cls: DefKey, name: str) -> Any:
        """The value of class constant *name* on *cls* (its MRO's first assignment), read from the source."""
        order = self.mro(cls)
        if order is None:
            raise _Unread(name)
        for one in order:
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef):
                raise _Unread(name)
            for st in node.body:
                targets = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    value = st.value if isinstance(st, (ast.Assign, ast.AnnAssign)) else None
                    if value is None:
                        continue  # a declaration with no value: read further up
                    self._only_store(cls, one, node, name)
                    found = self._value(one, node, value)
                    if isinstance(found, (list, dict, set)) and not self.read_only(name):
                        raise _Unread(f"{name}: a mutable constant used other than read-only")
                    return found
        raise _Unread(name)

    def read_only(self, name: str) -> bool:
        """Whether every reference to *name* over the corpus reads it and changes nothing (R740 2; stores.py)."""
        if name not in self._read_only:
            self._read_only[name] = stores.read_only_everywhere(self._trees.values(), name)
        return self._read_only[name]

    # --- no other store (R733 1) ---

    def _only_store(self, cls: DefKey, owner: DefKey, owner_node: ast.ClassDef, name: str) -> None:
        """Raise _Unread unless the class constant *name* read on *cls* from *owner*'s body is its only binding there
        (no second assignment, no augmented one, no del), and no store elsewhere may reach *cls*: ``self.name`` /
        ``cls.name`` in a method of a class on *cls*'s MRO, ``C.name`` for such a class, any other receiver whose
        class (mypy's) is on *cls*'s MRO or is not known, a setattr naming it."""
        bound = 0
        for st in owner_node.body:
            if isinstance(st, ast.Assign):
                targets: list[ast.expr] = list(st.targets)
            elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                targets = [st.target] if not (isinstance(st, ast.AnnAssign) and st.value is None) else []
            elif isinstance(st, ast.Delete):
                targets = list(st.targets)
            else:
                continue
            bound += sum(1 for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and n.id == name)
        if bound != 1:
            raise _Unread(f"{name}: {bound} bindings in {owner.qualname}")
        order = self.mro(cls)
        if order is None:
            raise _Unread(name)
        for classes in self._stores_of(name):
            if classes is None or classes & set(order):
                raise _Unread(f"{name}: stored elsewhere")

    def _stores_of(self, name: str) -> list[Optional[frozenset[DefKey]]]:
        if self._stores is None:
            self._stores = self._store_census()
        return self._stores.get(name, [])

    def _store_census(self) -> dict[str, list[Optional[frozenset[DefKey]]]]:
        """Every store naming a constant attribute (the shared reader, panda/stores.py: assignments, setattr,
        ``obj.__setattr__``, ``object.__setattr__``, ``super().__setattr__``, ``_orig_setattr``, ``obj.__dict__[k]``),
        by name, with the classes it may reach (None: not known).  Before M2 step 2 this read ``obj.__setattr__``'s name
        from its second argument and missed the last four forms (no effect on pins s and j: no knob name is stored by
        them)."""
        found: dict[str, list[Optional[frozenset[DefKey]]]] = {}
        for module, tree in self._trees.items():
            owners: dict[int, DefKey] = {}
            for top in tree.body:
                if isinstance(top, ast.ClassDef):
                    for st in top.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            for one in ast.walk(st):
                                owners.setdefault(id(one), DefKey(module, top.name))
            for site in stores.store_sites(tree):
                if site.name is None:
                    continue  # a computed name: R733 reads the stores naming a constant
                receiver = site.receiver if site.receiver is not None else ast.Name("self", ast.Load())
                found.setdefault(site.name, []).append(self._receiver_classes(module, receiver, owners.get(id(site.node))))
        return found

    def _receiver_classes(self, module: Any, receiver: ast.expr, owner: Optional[DefKey]) -> Optional[frozenset[DefKey]]:
        if isinstance(receiver, ast.Name) and receiver.id in ("self", "cls") and owner is not None:
            return frozenset({owner})
        if isinstance(receiver, ast.Name) and receiver.id in self._classes:
            return frozenset({self._classes[receiver.id]})
        if self._types is None:
            return None
        try:
            answer = self._types(span_of(module, receiver))
        except Exception:  # noqa: BLE001 -- a span the types do not hold
            return None
        if not isinstance(answer, tuple):
            return None
        keys = frozenset(one for one in answer if isinstance(one, DefKey))
        if any(not isinstance(one, DefKey) and type(one).__name__ != "OutsideType" for one in answer):
            return None  # a class object or anything not an instance's class: not known
        return keys

    def _value(self, cls: DefKey, cls_node: ast.ClassDef, value: ast.expr) -> Any:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError):
            pass
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys):
            return dict.fromkeys(k.value for k in value.keys)  # type: ignore[union-attr]  # keys read, values never
        listed = self._fields_of(cls, cls_node, value)
        if listed is not None:
            return listed
        raise _Unread("not a literal")

    def _fields_of(self, cls: DefKey, cls_node: ast.ClassDef, value: ast.expr) -> Optional[tuple[str, ...]]:
        """The SpecBase family's census form: ``NAME = tuple([V.F for V in SRC])``, SRC a class constant tuple of
        calls to a module-level ``T = namedtuple("T", [fields])``, F one of the fields; each call's literal argument at
        F's position or keyword F.  Any other shape is not read."""
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "tuple"
                and len(value.args) == 1 and not value.keywords):  # fmt: skip
            return None
        comp = value.args[0]
        if not (isinstance(comp, ast.ListComp) and len(comp.generators) == 1):
            return None
        gen = comp.generators[0]
        if gen.ifs or gen.is_async or not isinstance(gen.target, ast.Name) or not isinstance(gen.iter, ast.Name):
            return None
        elt = comp.elt
        if not (isinstance(elt, ast.Attribute) and isinstance(elt.value, ast.Name) and elt.value.id == gen.target.id):
            return None
        source = None
        for st in cls_node.body:
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == gen.iter.id for t in st.targets):
                source = st.value
        if not isinstance(source, ast.Tuple):
            return None
        out = []
        for item in source.elts:
            if not isinstance(item, ast.Call) or not isinstance(item.func, ast.Name):
                return None
            fields = self._namedtuple_fields(cls, item.func.id)
            if fields is None or elt.attr not in fields:
                return None
            at = fields.index(elt.attr)
            keyed = [k.value for k in item.keywords if k.arg == elt.attr]
            got = keyed[0] if keyed else item.args[at] if at < len(item.args) else None
            if not (isinstance(got, ast.Constant) and isinstance(got.value, str)):
                return None
            out.append(got.value)
        return tuple(out)

    def _namedtuple_fields(self, cls: DefKey, name: str) -> Optional[list[str]]:
        module = self._tree_of(cls.module)
        if module is None:
            return None
        for st in module.body:
            if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id == name and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Name) and st.value.func.id == "namedtuple"
                    and len(st.value.args) == 2):  # fmt: skip
                try:
                    fields = ast.literal_eval(st.value.args[1])
                except (ValueError, SyntaxError, TypeError):
                    return None
                if isinstance(fields, (list, tuple)) and all(isinstance(one, str) for one in fields):
                    return list(fields)
        return None

    def columns(self, cls: DefKey, source: str) -> _Columns:
        """*cls*'s columns from its constant *source*, and which take a sequence: the keys of ``_seqAttrMap`` (its
        values -- a sequence's text, often an f-string over the schema -- are never read: the place is a hole)."""
        names = self._constant(cls, source)
        if not (isinstance(names, (tuple, list)) and all(isinstance(one, str) for one in names)):
            raise _Unread(source)
        return _Columns(tuple(names), self._seq_keys(cls))

    def constant(self, cls: DefKey, name: str) -> Optional[Any]:
        """The class constant *name* on *cls* as the census reads it (only-store check; a mutable one used read-only
        everywhere, R740 2), or None where it is not read: the Write records' column lists and listed names."""
        try:
            return self._constant(cls, name)
        except _Unread:
            return None

    def column_list(self, cls: DefKey, source: str) -> Optional[tuple[str, ...]]:
        """*cls*'s column list *source* as the census reads it (a constant of strings, its only-store check holding),
        or None where it is not read: the Write records' birth / load / fill (M2 step 2, R737)."""
        try:
            names = self._constant(cls, source)
        except _Unread:
            return None
        if not (isinstance(names, (tuple, list)) and all(isinstance(one, str) for one in names)):
            return None
        return tuple(names)

    def _seq_keys(self, cls: DefKey) -> frozenset[str]:
        """The keys of ``_seqAttrMap`` along *cls*'s MRO: a dict display with string keys; none assigned is empty;
        any other form is not read."""
        order = self.mro(cls)
        if order is None:
            raise _Unread("_seqAttrMap")
        for one in order:
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef):
                raise _Unread("_seqAttrMap")
            for st in node.body:
                targets = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
                if not any(isinstance(t, ast.Name) and t.id == "_seqAttrMap" for t in targets):
                    continue
                value = getattr(st, "value", None)
                if value is None:
                    continue
                if not isinstance(value, ast.Dict) or any(
                    not (isinstance(key, ast.Constant) and isinstance(key.value, str)) for key in value.keys
                ):
                    raise _Unread("_seqAttrMap")
                self._only_store(cls, one, node, "_seqAttrMap")
                if not self.read_only("_seqAttrMap"):
                    raise _Unread("_seqAttrMap: used other than read-only")  # R740 2: a dict changed in place
                return frozenset(key.value for key in value.keys)  # type: ignore[union-attr]
        return frozenset()

    # --- what a valuesMap flush carries (M2 step 4 1b) ---

    def class_named(self, name: str) -> Optional[DefKey]:
        """The corpus class of *name*, where one class has it (the census's own map), else None."""
        return self._classes.get(name)

    def values_map(self, cls: DefKey) -> Optional[ValuesMapRead]:
        """What *cls*'s valuesMap carries (:class:`ValuesMapRead`), or None: a body not in the table, a knob not read,
        a class not known, or a class below *cls* resolving one of :data:`CARRY_METHODS` to another body (the object
        may be of that class, R835 2)."""
        if cls not in self._values_maps:
            self._values_maps[cls] = None if self.differs_below(cls) else self._values_map(cls)
        return self._values_maps[cls]

    def node(self, def_: DefKey) -> Optional[ast.AST]:
        """The node of the def or class *def_*, or None where the view holds none."""
        return self._node_or_none(def_)

    def method_def(self, cls: DefKey, method: str,
                   mro: Optional[Callable[[DefKey], Any]] = None) -> Optional[DefKey]:  # fmt: skip
        """The one def *method* runs on an object of *cls* or of any corpus class below it (:meth:`lookup`), or
        None."""
        found = self.lookup(cls, method, mro)
        return found[0] if found is not None else None

    def lookup(self, cls: DefKey, method: str, mro: Optional[Callable[[DefKey], Any]] = None
               ) -> Optional[tuple[DefKey, frozenset[DefKey], frozenset[str]]]:  # fmt: skip
        """The one def *method* runs on an object of *cls* or of any corpus class below it (the bulk tie, R1076 C / D,
        R1079 P1 / P2, R1080 / R1081's member list), with the class set it rests on (the corpus classes of the MROs of
        *cls* and of every class below) and the outside classes in those MROs.  *mro*: mypy's MROs
        (types_mypy.Types.mro), read where given; else this census's own, by the bases' names.

        Along each MRO, the first class whose body binds the name binds it exactly once, at its body's top level, by a
        ``def`` with no decorator, and that def is the same for every class.  In every class of the set: no class
        decorator, no keyword (a metaclass), and ``__getattribute__`` bound nowhere or once, at the top level, by an
        undecorated def whose body is in :data:`TRANSPARENT_GETATTRIBUTE`; no outside class in an MRO but ``object``.

        None where it is not so, where an MRO does not resolve, where no corpus class binds the name, or where a class
        may be below: one whose MRO does not resolve, or one not at a module's top level (its MRO is not read), naming
        among its bases *cls* or a class below it."""
        orders = self._orders(cls, mro)
        if orders is None:
            return None
        mine, read = self._bound_def(orders[0], method)
        if not read or mine is None:
            return None
        if any(self._bound_def(order, method) != (mine, True) or not self._lookup_facts(order) for order in orders):
            return None
        classes, outside = _the_set(orders)
        return mine, classes, outside

    def family(self, cls: DefKey, mro: Optional[Callable[[DefKey], Any]] = None
               ) -> Optional[tuple[frozenset[DefKey], frozenset[str]]]:  # fmt: skip
        """The class set an object of *cls* may be of (:meth:`lookup`'s): the corpus classes of the MROs of *cls* and
        of every class below it, and the outside classes in them; None where an MRO does not resolve or a class may be
        below."""
        orders = self._orders(cls, mro)
        return _the_set(orders) if orders is not None else None

    def store_plain(self, cls: DefKey, attribute: str, mro: Optional[Callable[[DefKey], Any]] = None) -> Optional[str]:
        """Why a store of *attribute* on an object of *cls* may run code beside setting it, or None where it is plain
        (the wiring, R1089 2): every class of the set binds ``__setattr__`` nowhere or once, at its top level, by an
        undecorated def whose body is in :data:`KNOWN` storing the value as given (its helper too); no class of the
        set binds the attribute but as a slot or a plain class value (a constant or a display of constants: no
        property, no object with ``__set__``); no outside class in an MRO but ``object``."""
        orders = self._orders(cls, mro)
        if orders is None:
            return "a class of the object's set not read (its MRO, or a class that may be below)"
        for one in {member for order in orders for member in order}:
            if not isinstance(one, DefKey):
                if getattr(one, "fqname", None) != "builtins.object":
                    return f"an outside class in its MRO ({getattr(one, 'fqname', one)})"
                continue
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef):
                return f"a class not read ({one.qualname})"
            if node.decorator_list or node.keywords:
                return f"a class decorator or keyword on {one.qualname}"
            for name in ("__setattr__", attribute):
                bindings = [st for st in _class_statements(node.body) if name in _bound_names(st)]
                if not bindings:
                    continue
                (only, *more) = bindings
                top = any(only is st for st in node.body)
                if name == "__setattr__":
                    shape = KNOWN.get(("__setattr__", body_hash(only, one.qualname.rsplit(".", 1)[-1]))) if (
                        isinstance(only, ast.FunctionDef) and not only.decorator_list) else None  # fmt: skip
                    if more or not top or shape is None or not shape.stores_given or (
                            shape.via is not None and not self._via_read(one, shape.via)):  # fmt: skip
                        return f"a __setattr__ not read in {one.qualname}"
                elif more or not top or not _plain_value(only):
                    return f"{attribute} bound in {one.qualname} by a form that may run code on a store"
        return None

    def construction(self, cls: DefKey, mro: Optional[Callable[[DefKey], Any]] = None
                     ) -> tuple[Optional[DefKey], Optional[str]]:  # fmt: skip
        """What a call of the class *cls* runs on the new object (R1089 1): the first ``__init__`` along its MRO (None:
        object's, which runs nothing), and why it is not read where it is not -- an MRO not resolved, an outside class
        in it but ``object``, a class keyword (a metaclass's ``__call__``) or a ``__new__`` in a class of it, an
        ``__init__`` bound by another form than one top-level undecorated def."""
        order = self._mro_reader(mro)(cls)
        if order is None:
            return None, "its MRO not read"
        for one in order:
            if not isinstance(one, DefKey):
                if getattr(one, "fqname", None) != "builtins.object":
                    return None, f"an outside class in its MRO ({getattr(one, 'fqname', one)})"
                continue
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef):
                return None, f"a class not read ({one.qualname})"
            if node.keywords:
                return None, f"a class keyword (a metaclass) on {one.qualname}"
            if any("__new__" in _bound_names(st) for st in _class_statements(node.body)):
                return None, f"a __new__ in {one.qualname}"
        for one in order:
            if not isinstance(one, DefKey):
                continue
            node = self._node_or_none(one)
            bindings = [st for st in _class_statements(node.body) if "__init__" in _bound_names(st)]  # type: ignore
            if not bindings:
                continue
            (only, *more) = bindings
            if (more or not isinstance(only, (ast.FunctionDef, ast.AsyncFunctionDef)) or only.decorator_list
                    or not any(only is st for st in node.body)):  # type: ignore[union-attr]  # fmt: skip
                return None, f"an __init__ of another form in {one.qualname}"
            return DefKey(one.module, f"{one.qualname}.__init__"), None
        return None, None

    def _via_read(self, cls: DefKey, via: str) -> bool:
        _body, shape = self._known(cls, via)
        return shape is not None and shape.stores_given

    def _orders(self, cls: DefKey, mro: Optional[Callable[[DefKey], Any]]) -> Optional[list[list[Any]]]:
        """The MROs of *cls* and of every class below it (mypy's where given), *cls*'s first; None where one does not
        resolve or a class may be below (one whose MRO does not resolve, or one not at a module's top level, naming
        among its bases *cls* or a class below)."""
        order_of = self._mro_reader(mro)
        first = order_of(cls)
        if first is None:
            return None
        orders = [first]
        below = {cls.qualname.rsplit(".", 1)[-1]}
        unresolved: list[ast.AST] = []
        for other in self._classes_all():
            if other == cls:
                continue
            order = order_of(other)
            if order is None:
                node = self._node_or_none(other)
                if node is not None:
                    unresolved.append(node)
                continue
            if cls in order:
                below.add(other.qualname.rsplit(".", 1)[-1])
                orders.append(order)
        if any(isinstance(node, ast.ClassDef) and below & _base_names(node) for node in [*unresolved, *self._nested()]):
            return None  # it may be below
        return orders

    def _lookup_facts(self, order: Optional[list[Any]]) -> bool:
        """The member list's facts for the classes of one MRO (R1081): no outside class but object, no class decorator
        or keyword, ``__getattribute__`` absent or the transparent body (R1079 P2)."""
        for one in order or ():
            if not isinstance(one, DefKey):
                if getattr(one, "fqname", None) != "builtins.object":
                    return False
                continue
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef) or node.decorator_list or node.keywords:
                return False
            hooks = [st for st in _class_statements(node.body) if "__getattribute__" in _bound_names(st)]
            if not hooks:
                continue
            (only, *more) = hooks
            if (more or not isinstance(only, ast.FunctionDef) or only.decorator_list
                    or not any(only is st for st in node.body)
                    or body_hash(only, one.qualname.rsplit(".", 1)[-1]) not in TRANSPARENT_GETATTRIBUTE):  # fmt: skip
                return False
        return True

    def _mro_reader(self, mro: Optional[Callable[[DefKey], Any]]) -> Callable[[DefKey], Optional[list[Any]]]:
        """A class's MRO as :meth:`method_def` reads it: mypy's where given (corpus classes and outside ones; None
        where mypy names none or ends it unknown), else this census's own."""
        if mro is None:
            return self.mro

        def read(cls: DefKey) -> Optional[list[Any]]:
            found = mro(cls)
            if not isinstance(found, tuple) or not found:
                return None
            if not all(isinstance(one, DefKey) or type(one).__name__ == "OutsideType" for one in found):
                return None
            return list(found)

        return read

    def _nested(self) -> list[ast.ClassDef]:
        """Every class of the corpus's trees not at a module's top level."""
        if self._nested_classes is None:
            top = {id(node) for tree in self._trees.values() for node in tree.body}
            self._nested_classes = [node for tree in self._trees.values() for node in ast.walk(tree)
                                    if isinstance(node, ast.ClassDef) and id(node) not in top]  # fmt: skip
        return self._nested_classes

    def _bound_def(self, order: Optional[list[Any]], method: str) -> tuple[Optional[DefKey], bool]:
        """The def the first class of *order* (an MRO) binding *method* binds it to (None: another form, or a class
        outside the corpus that may bind it), and whether the MRO was read (False: none, or a class node not held)."""
        if order is None:
            return None, False
        for one in order:
            if not isinstance(one, DefKey):
                if getattr(one, "fqname", None) == "builtins.object" and not hasattr(object, method):
                    continue
                return None, True
            node = self._node_or_none(one)
            if not isinstance(node, ast.ClassDef):
                return None, False
            bindings = [st for st in _class_statements(node.body) if method in _bound_names(st)]
            if not bindings:
                continue
            (only, *more) = bindings
            if (more or not isinstance(only, (ast.FunctionDef, ast.AsyncFunctionDef)) or only.decorator_list
                    or not any(only is st for st in node.body)):  # fmt: skip
                return None, True  # a second binding, another form, a decorator, or a def in an arm (R1079 P1)
            return DefKey(one.module, f"{one.qualname}.{method}"), True
        return None, True

    def body_key(self, def_: DefKey) -> Optional[str]:
        """The hash (:func:`body_hash`) the def *def_* is known by, its own class's name read as ``CLS``; None where the
        view holds no function there."""
        node = self._node_or_none(def_)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        return body_hash(node, def_.qualname.rsplit(".", 1)[0].rsplit(".", 1)[-1])  # type: ignore[arg-type]

    def differs_below(self, cls: DefKey) -> list[tuple[DefKey, str]]:
        """The (class, method) pairs where a corpus class below *cls* resolves a method of :data:`CARRY_METHODS` to
        another def than *cls* does; a class whose MRO does not resolve while a base's name is *cls*'s counts too
        (it may be below, ``("?", ...)``)."""
        mine = {method: self._resolve(cls, method) for method in CARRY_METHODS}
        name = cls.qualname.rsplit(".", 1)[-1]
        found: list[tuple[DefKey, str]] = []
        for other in self._classes_all():
            if other == cls:
                continue
            order = self.mro(other)
            if order is None:
                node = self._node_or_none(other)
                bases = [ast.unparse(b).rsplit(".", 1)[-1] for b in getattr(node, "bases", ())]
                if isinstance(node, ast.ClassDef) and name in bases:
                    found.append((other, "?"))
                continue
            if cls not in order:
                continue
            for method in CARRY_METHODS:
                if self._resolve(other, method) != mine[method]:
                    found.append((other, method))
        return found

    def _classes_all(self) -> list[DefKey]:
        """Every module-level class of the corpus's trees (names two classes share included)."""
        if self._all_classes is None:
            self._all_classes = [DefKey(module, node.name) for module, tree in self._trees.items()
                                 for node in tree.body if isinstance(node, ast.ClassDef)]  # fmt: skip
        return self._all_classes

    def _values_map(self, cls: DefKey) -> Optional[ValuesMapRead]:
        try:
            body, shape = self._known(cls, "valuesMap")
            if body is None or shape is None:
                return None
            columns = self._constant(cls, shape.source)
            if not (isinstance(columns, (tuple, list)) and all(isinstance(one, str) for one in columns)):
                return None
            seq = self._seq_keys(cls) if shape.skip_seq else frozenset()
            overridden = self._names(cls, shape.override[0]) if shape.override else frozenset()
            zero = self._names(cls, "_zeroAttrs") if {NULL_SENTINEL, NONE_TO_ZERO} & set(shape.transforms) \
                else frozenset()  # fmt: skip
            excluded, set_transforms, given = self._setattr(cls)
            get_transforms, gets = self._getattribute(cls)
            truncating = TRUNCATE in shape.transforms or TRUNCATE in set_transforms
            limit = self._constant(cls, "_limitLength") if truncating else {}
            if not (isinstance(limit, dict)
                    and all(isinstance(k, str) and isinstance(v, int) for k, v in limit.items())):  # fmt: skip
                return None
        except _Unread:
            return None
        params = tuple(one.arg for one in body.args.args[1:])
        defaults = dict(zip(params[len(params) - len(body.args.defaults):], body.args.defaults, strict=True))
        return ValuesMapRead(frozenset(columns), seq, shape.skip_unchanged, overridden, zero,
                             tuple(sorted(limit.items())), shape.transforms, params,
                             tuple((k, v.value) for k, v in defaults.items() if isinstance(v, ast.Constant)),
                             excluded, set_transforms, given, get_transforms, gets)  # fmt: skip

    def _known(self, cls: DefKey, method: str) -> tuple[Optional[ast.FunctionDef], Optional[Shape]]:
        """The body *method* resolves to on *cls* and its table entry, if any."""
        target = self._resolve(cls, method)
        body = self._node_or_none(target) if target is not None else None
        if not isinstance(body, ast.FunctionDef) or target is None:
            return None, None
        return body, KNOWN.get((method, body_hash(body, target.qualname.rsplit(".", 1)[0])))

    def _names(self, cls: DefKey, name: str) -> frozenset[str]:
        value = self._constant(cls, name)
        if not (isinstance(value, (tuple, list, set, frozenset)) and all(isinstance(one, str) for one in value)):
            raise _Unread(name)
        return frozenset(value)

    def getattribute(self, cls: DefKey) -> tuple[tuple[str, ...], bool]:
        """What *cls*'s ``__getattribute__`` applies to an attribute's value when it is read, and whether its body is
        in the table (R851: heldfrom's field end reads it): ``((), True)`` where no corpus class defines one."""
        return self._getattribute(cls)

    def _getattribute(self, cls: DefKey) -> tuple[tuple[str, ...], bool]:
        """What *cls*'s __getattribute__ applies to a value read (R835 1), and whether its body is known: object's where
        no corpus class defines one.  __getattr__ runs only where the lookup fails, so it answers no attribute a store
        has set."""
        if self._resolve(cls, "__getattribute__") is None:
            return (), True
        _body, shape = self._known(cls, "__getattribute__")
        return (shape.transforms, True) if shape is not None else ((), False)

    def _setattr(self, cls: DefKey) -> tuple[Optional[frozenset[str]], tuple[str, ...], bool]:
        """What *cls*'s __setattr__ keeps out of the changed set, its set-time transforms, and whether it stores the
        value as given (after those): object's where no corpus class defines one; (None, (), False) where its body,
        or the helper it stores through (resolved along *cls*'s MRO, R826), is not in the table."""
        if self.mro(cls) is None:
            return None, (), False
        if self._resolve(cls, "__setattr__") is None:
            return frozenset(), (), True  # object's: stores as given, keeps no changed set
        _body, shape = self._known(cls, "__setattr__")
        if shape is None or not shape.stores_given:
            return None, (), False
        if shape.via is not None:
            _helper, via = self._known(cls, shape.via)
            if via is None or not via.stores_given:
                return None, (), False
        try:
            excluded = self._names(cls, shape.excluded) if shape.excluded else frozenset()
        except _Unread:
            return None, (), False
        return excluded, shape.transforms, True

    # --- the answers ---

    def _answer(self, node: E.Call, target: DefKey, cls: DefKey, method: str) -> Optional[T.SqlTemplate]:
        body = self._node_or_none(target)
        if not isinstance(body, ast.FunctionDef):
            return None
        owner = target.qualname.rsplit(".", 1)[0]
        shape = KNOWN.get((method, body_hash(body, owner)))
        if shape is None:
            return None
        try:
            args = _arguments(node, body)
            cols = self.columns(cls, shape.source)
        except _Unread:
            return None
        at = node.span
        try:
            if method == "columnNames":
                return _column_names(shape, cols, args, at)
            if method == "bindValuesExpression":
                return _bind_values(shape, cols, args, at)
            made = _bind_update(shape, cols, args, at)
        except _Unread:
            return None
        if shape.changed and at is not None:
            self.changed_at.add(at)
        return made


_UNKNOWN = object()


def _arguments(node: E.Call, body: ast.FunctionDef) -> dict[str, Any]:
    """The call's arguments by the body's parameter names (cls / self left out): a constant's value; a name or any
    other expression as _UNKNOWN; an argument the body does not take raises _Unread."""
    params = [a.arg for a in body.args.args]
    if params and params[0] in ("cls", "self"):
        params = params[1:]
    out: dict[str, Any] = {}
    for i, arg in enumerate(node.args):
        if i >= len(params):
            raise _Unread("positional")
        out[params[i]] = arg.value if isinstance(arg, E.Constant) else _UNKNOWN
    known = {a.arg for a in body.args.args} | {a.arg for a in body.args.kwonlyargs}
    for kw in node.keywords:
        if kw.arg is None or kw.arg not in known:
            raise _Unread("keyword")
        out[kw.arg] = kw.value.value if isinstance(kw.value, E.Constant) else _UNKNOWN
    return out


def _flag(args: dict[str, Any], name: str, default: Optional[bool]) -> bool:
    value = args.get(name, default)
    if value is _UNKNOWN or not isinstance(value, bool):
        raise _Unread(name)
    return value


def _template(items: Sequence[object], at: Optional[Span], before: str = "", after: str = "") -> T.SqlTemplate:
    """Items joined by commas, each a text or a Hole, with *before* and *after*; adjacent texts one Literal."""
    parts: list[T.Part] = []
    pending = before

    def flush() -> None:
        nonlocal pending
        if pending:
            parts.append(T.Literal(pending, at))  # type: ignore[arg-type]
            pending = ""

    for i, item in enumerate(items):
        if i:
            pending += ","
        if isinstance(item, T.Hole):
            flush()
            parts.append(item)
        else:
            pending += str(item)
    pending += after
    flush()
    return T.SqlTemplate(tuple(parts))


def _column_names(shape: Shape, cols: _Columns, args: dict[str, Any], at: Optional[Span]) -> T.SqlTemplate:
    prefix = args.get("prefix") if shape.prefix else None
    if prefix is _UNKNOWN or (prefix is not None and not isinstance(prefix, str)):
        raise _Unread("prefix")
    names = list(cols.names)
    if shape.with_mod and _flag(args, "withMod", False):
        names.append("modificationTime")
    if not shape.defaults:
        return _template([f"{prefix}.{one}" if prefix is not None else one for one in names], at)
    use_seq = _flag(args, "useSeq", False)
    skip = _flag(args, "skipDefaultAttr", False)
    defaults = args.get("defaultVales", None)
    if defaults is _UNKNOWN:
        if skip:
            return T.SqlTemplate((T.Hole(None, COPY_COLUMNS),))
        items: list[object] = []
        for one in names:
            if use_seq and one in cols.seq:
                items.append(T.Hole(None, DB_ASSIGNED))
            else:
                items.append(T.Hole(None, COPY_DEFAULT))
        return _template(items, at)
    if defaults is not None:
        raise _Unread("defaultVales")  # a constant mapping is not an E.Constant: not read
    items = []
    for one in names:
        if skip and one in cols.seq:
            continue
        items.append(T.Hole(None, DB_ASSIGNED) if use_seq and one in cols.seq else one)
    return _template(items, at)


def _bind_values(shape: Shape, cols: _Columns, args: dict[str, Any], at: Optional[Span]) -> T.SqlTemplate:
    use_seq = _flag(args, "useSeq", shape.seq) if shape.seq is not None else False
    items: list[object] = [T.Hole(None, DB_ASSIGNED) if use_seq and one in cols.seq else f":{one}" for one in cols.names]
    if shape.with_mod and _flag(args, "withMod", False):
        items.append(":modificationTime")
    return _template(items, at, before="VALUES(", after=")" + shape.trailing)


def _bind_update(shape: Shape, cols: _Columns, args: dict[str, Any], at: Optional[Span]) -> T.SqlTemplate:
    if args:
        raise _Unread("arguments")
    if not shape.changed:
        return _template([f"{one}=:{one}" for one in cols.names], at)
    alternatives = tuple((T.Literal(f"{one}=:{one}", at),) for one in cols.names)  # type: ignore[arg-type]
    parts: list[T.Part] = [T.Repeat(alternatives, listed=True, joiner=",")]
    if shape.trailing:
        parts.append(T.Literal(shape.trailing, at))  # type: ignore[arg-type]
    return T.SqlTemplate(tuple(parts))


def _the_set(orders: list[list[Any]]) -> tuple[frozenset[DefKey], frozenset[str]]:
    """The corpus classes of *orders* (MROs) and the outside classes' names in them."""
    classes = frozenset(one for order in orders for one in order if isinstance(one, DefKey))
    outside = frozenset(getattr(one, "fqname", "") for order in orders for one in order if not isinstance(one, DefKey))
    return classes, outside


def _plain_value(st: ast.stmt) -> bool:
    """A class-body binding that cannot run code on an instance's store: an assignment of a constant or a display of
    constants (no call, no name: a property or an object with ``__set__`` would)."""
    value = getattr(st, "value", None) if isinstance(st, (ast.Assign, ast.AnnAssign)) else None
    if value is None:
        return False
    return all(isinstance(node, (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Load, ast.UnaryOp, ast.USub))
               for node in ast.walk(value))  # fmt: skip


def _base_names(node: ast.ClassDef) -> set[str]:
    """The bare names of a class's bases (``a.B[T]`` -> ``B``)."""
    return {ast.unparse(base).split("[")[0].rsplit(".", 1)[-1] for base in node.bases}


def _class_statements(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    """A class body's statements, those of its compound statements (if / try / for / while / with arms) included, a
    nested def's or class's body not."""
    out: list[ast.stmt] = []
    for st in body:
        out.append(st)
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for name in ("body", "orelse", "finalbody"):
            out.extend(_class_statements(getattr(st, name, None) or []))
        for handler in getattr(st, "handlers", None) or []:
            out.extend(_class_statements(handler.body))
        for case in getattr(st, "cases", None) or []:
            out.extend(_class_statements(case.body))
    return out


def _bound_names(st: ast.stmt) -> set[str]:
    """The names *st* binds in its own scope: a def's or class's name, an assignment's (an annotation without a value
    binds none), a loop's or a with's target, an import's, a walrus's in its header, a handler's ``as``."""
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {st.name}
    targets: list[ast.AST] = []
    if isinstance(st, ast.Assign):
        targets = list(st.targets)
    elif isinstance(st, (ast.AnnAssign, ast.AugAssign)) and (st.value is not None):
        targets = [st.target]
    elif isinstance(st, (ast.For, ast.AsyncFor)):
        targets = [st.target]
    elif isinstance(st, (ast.With, ast.AsyncWith)):
        targets = [item.optional_vars for item in st.items if item.optional_vars is not None]
    elif isinstance(st, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).split(".")[0] for alias in st.names}
    found = {one.id for target in targets for one in ast.walk(target) if isinstance(one, ast.Name)}
    if isinstance(st, (ast.If, ast.While)):
        header: list[ast.AST] = [st.test]
    elif isinstance(st, (ast.For, ast.AsyncFor)):
        header = [st.iter]
    elif isinstance(st, (ast.With, ast.AsyncWith)):
        header = [item.context_expr for item in st.items]
    elif isinstance(st, getattr(ast, "Match", ())):
        header = [st.subject]  # type: ignore[attr-defined]
    elif isinstance(st, (ast.Try, getattr(ast, "TryStar", ast.Try))):
        header = []
    else:
        header = [st]
    found |= {one.target.id for part in header for one in ast.walk(part)
              if isinstance(one, ast.NamedExpr) and isinstance(one.target, ast.Name)}  # fmt: skip
    found |= {handler.name for handler in getattr(st, "handlers", None) or [] if handler.name}
    return found
