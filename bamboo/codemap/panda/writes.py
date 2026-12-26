"""The Write records of every attribute store, and writers_of (spec v0.45 11.1 Write, 11.3 writers_of; M2 step 2).

Every store the shared reader finds (panda/stores.py) is a Write -- R717 1: every attribute store, not only those on a
class with columns -- one per (site, class) where the receiver's class is known, else one with ``attribute`` absent
and the stored ``name`` kept (v0.45.1).  Fields set here (step 2): site, scope, attribute, name, kind, many, value
(WriteValue), via; columns / table are left empty on these Writes and resolved by writers_of until M3 (R735 4);
co_writes / records_history come with step 3, persisted_by with step 4 -- until then ``persisted_open`` says
"not-read-yet", so no reader takes the empty list for "none".  The wiring (v0.45.12, panda.persisted.with_persisted)
rewrites both on every attribute Write: persisted_open's causes a closed name each, with the Span they open at.

A store whose name is computed is placed by where it sits (the querier's R735 ask; R737's conditions), so that
writers_of is open only where a store may truly write any attribute:
- ``setattr-impl``: in a class's own ``__setattr__`` (or SpecBase's ``_orig_setattr``, the same store past it),
  on the method's own object, the stored name its own name parameter, never rebound -- the mechanism of every store
  on the class, each of which is a Write already;
- ``birth``: in ``__init__``, on the method's own object, inside ``for V in self.<list>`` with V the stored name (bound
  once) and <list> the column list the census reads (its only-store check holding): one Write per column, the store's
  value (W10's birth values);
- ``pickle-load``: in ``__setstate__``, on the method's own object, the name the column list's
  (``self.<list>[i]``, or a loop over it) and the value the state parameter's (``state[i]``) or a constant: the
  pickle hop's arrival, one Write per column;
- ``fill``: in ``pack``, on the method's own object, a body the census knows (its hash), the name the column list's
  (``self.<list>[i]``, a local bound once to it, or a loop over it): a row put on the object, one Write per column,
  recorded as a load ("load: Fill, M2b") until M2b's Fill;
- ``listed`` (R740): anywhere else, the stored name exactly a loop variable (bound once, not derived) of a loop
  holding the store, over a constant the census reads -- a class constant through the method's own object, a class
  named or an object of known classes; a module constant bound once at the module's level (no ``global`` of it, no
  ``mod.name`` store); a display; their ``+``; ``enumerate`` of one, a dict's keys (``.items()`` / ``.keys()`` / the
  dict).  A mutable one (a list, a dict) is read only where every reference to its name over the corpus is a read
  (stores.read_only_everywhere: no alias, no call taking it).  One Write per name, on the receiver's classes, or with
  the name alone where they are not known;
- ``open``: anywhere else, or where a condition fails -- every attribute of its classes, or of every class where none
  is known.

A method runs as its class and as every corpus class below it, each with its own column list: a birth / load / fill
(and a listed store on the method's own object) is read per class -- a class whose list is not read, or that may be
below the method's class (core.bases.ClassBases.below), is ``open`` for that class.  A computed-name Write keeps
its class in ``owner`` (v0.45.1).  writers_of answers the attribute-known, birth, listed and open Writes; setattr-impl,
pickle-load and fill stay in the dump, no writer of it and nothing kept open (R741 2).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Union

from bamboo.codemap.core import expr as E
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.census import ASSUMED
from bamboo.codemap.core.classes import SELF_IS_ITS_CLASS, SUBCLASSES_IN_CORPUS
from bamboo.codemap.core.corpus import span_of
from bamboo.codemap.core.flowview import UNSET
from bamboo.codemap.core.keys import (
    AttributeKey,
    DefKey,
    KeyFormError,
    ModuleBody,
    SiteKey,
    Span,
    StmtKey,
    from_json,
    to_json,
)
from bamboo.codemap.panda import ddlwriters, stores
from bamboo.codemap.panda import premises as premises_mod
from bamboo.codemap.panda.speccolumns import SpecColumns

NOT_READ_YET = "not-read-yet"
ROLES = ("setattr-impl", "birth", "pickle-load", "fill", "listed", "open")


@dataclass(frozen=True)
class PersistedEntry:
    """One statement an attribute store reaches its row by (spec 11.1 Write.persisted_by, v0.45.12; the wiring,
    R1088): the statement (its StatementKey), the hops taken on the ways to it (panda.persisted.HOPS), how the stored
    value reaches it (``as-stored`` / ``transformed`` with the transforms in order / ``unknown``), and whether it is
    kept on doubt (``may``: whether the flush carries the attribute is not decided)."""

    statement: Any
    hops: tuple[str, ...] = ()
    kind: str = "unknown"
    transforms: tuple[str, ...] = ()
    may: bool = False


@dataclass(frozen=True)
class BindValues:
    """What a bind may hold, as a reading other than the map's own says (spec 7.3 v0.45.4; M2 step 3b, R773): typed
    constants, *closed* where they are every value (a V outside is no value of the Write), else open (a V outside is
    unknown); *by* names the reading, "set_froms" (the old map's SetFrom sources, the stand-in until the map reads
    binds itself), or "fills" (the stores into the run's dict, panda.bindvalues; keys v0.45.49).  A value not wrapped in
    its Constant is refused: a reader of :attr:`plain` would take one for the other.

    *kept*, in a dump of KEYS_SCHEMA 0.45.49 to 0.45.54 alone: the values of *values* that the fills do not say and the
    SetFroms do: an open list may write them, and nothing is closed, or ruled out, by them.  *premises*: the assumed keys a closed list rests on beside
    ``movers.RUNNER_READS_ONLY``."""

    values: tuple[E.Constant, ...] = ()
    closed: bool = False
    by: str = "set_froms"
    kept: tuple[E.Constant, ...] = ()
    premises: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kept and (self.closed or not set(self.kept) <= set(self.values)):
            raise ValueError(f"kept values are some of an open list's: {self.kept!r}")
        if self.premises and not self.closed:
            raise ValueError(f"an open list rests on nothing: {self.premises!r}")
        if not all(isinstance(one, E.Constant) for one in self.values):
            raise TypeError(f"a bind's values are Constants: {self.values!r}")

    @property
    def plain(self) -> tuple[Any, ...]:
        """The values themselves, each out of its Constant."""
        return tuple(one.value for one in self.values)


@dataclass(frozen=True)
class WriteValue:
    """Spec 7.3's WriteValue: ``literal`` (a constant), ``runtime`` (anything else, its Expr where written alone),
    ``passthrough`` (another attribute's value, ``a.x = b.y``), ``no_transition`` (not made in step 2).  v0.45.3 (M2
    step 3, R760 1 / 6): *bind*, an SQL set's bind name (its value read later); *clock* (ClockUse's: "db", "local-utc",
    "local") and *offset*
    (its added term's Expr, kept whether it resolves or not) where the value is a clock's."""

    kind: str
    value: Optional[E.Expr] = None
    attr: Optional[AttributeKey] = None
    bind: Optional[str] = None
    clock: Optional[str] = None
    offset: Optional[E.Expr] = None
    #: v0.45.4 (M2 step 3b): a bind's values as the stand-in reads them; None where it says nothing.
    bind_values: Optional[BindValues] = None


@dataclass(frozen=True)
class Write:
    site: Union[StmtKey, SiteKey]
    scope: Union[DefKey, ModuleBody]
    attribute: Optional[AttributeKey]
    name: Optional[str]
    kind: str
    value: WriteValue
    via: Optional[str] = None
    role: Optional[str] = None
    owner: Optional[Any] = None
    many: bool = False
    columns: tuple = ()
    table: Optional[Any] = None
    co_writes: tuple = ()
    records_history: tuple = ()
    persisted_by: tuple = ()
    persisted_open: tuple = field(default_factory=lambda: ({"cause": NOT_READ_YET},))
    #: v0.45.3 (M2 step 3): an SQL Write's statement (the Writes with the same one on its table are its co-writes,
    #: R760 1 / R762 1); whether it is written only where its column changed (a repeated SET part, R760 2).
    statement: Optional[Any] = None
    if_changed: bool = False
    #: v0.45.11 (M2 step 5, the bulk tie; R1067 / R1068): where a deferred SQL Write runs -- the executemany that
    #: runs what its put stored (panda.bulktie).  Its site stays the put, where its text and binds are stored: a reader
    #: that times or orders the row's change reads runs_at; ``many`` stays the put's own rows.  None: it runs at its
    #: site.
    runs_at: Optional[SiteKey] = None
    #: v0.45.31 (R1675 4): an if_changed set whose column the object's own changed set names (panda.sqlwrites); its
    #: value is the object's at the flush, which a store need not have given
    changed_set: bool = False


class WriteBuilder:
    """The Writes of a corpus.  *view*: the FlowView (statement_of, function_of, node_of, constant_value, expr_of);
    *trees*: the corpus's modules; *classes*: its classes by name; *types*: the classes a store's object may be by Span
    (core.types_mypy.Types.store_classes), or None; *constant*: a class constant as the census reads it, or None
    where not read (panda/columnmethods.ColumnMethods.constant); *bases*: the classes' orders and what is below each
    when Python runs them (core.bases.ClassBases), :attr:`mro` and :attr:`runs_as` for every reader of this build's
    Writes; *read_only*: whether every reference to a name over the corpus reads it only (ColumnMethods.read_only;
    R740 2)."""

    def __init__(self, view: Any, trees: dict, classes: dict[str, DefKey], types: Optional[Callable[[Any], Any]],
                 bases: ClassBases, constant: Optional[Callable[[DefKey, str], Any]] = None,
                 read_only: Optional[Callable[[str], bool]] = None) -> None:  # fmt: skip
        self.view = view
        self.trees = trees
        self.classes = classes
        self.types = types
        self.constant = constant
        self.mro = bases.order
        self.bases = bases
        self.read_only = read_only
        self._runs: dict[DefKey, tuple[list[DefKey], list[DefKey]]] = {}
        self._stored: Optional[set[str]] = None
        #: The stores of a form the reader does not read (R742 2), as (module path, line, form): each an open Write.
        self.unread: list[tuple[str, int, str]] = []

    def writes(self) -> list[Write]:
        out: list[Write] = []
        for module, tree in self.trees.items():
            parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for site in stores.store_sites(tree):
                out.extend(self._writes_of(module, site, parents))
            for site in stores.unread_sites(tree):
                self.unread.append((getattr(module, "path", str(module)), getattr(site.node, "lineno", 0), site.form))
                out.extend(self._writes_of(module, site, parents))
        return self._with_side_writes(out)

    # --- the class's own __setattr__'s side writes (W6, M2 step 3) ---

    def _with_side_writes(self, writes: list[Write]) -> list[Write]:
        """Each Write through a class's own ``__setattr__`` (no ``via``) gains as co_writes the stores that body
        makes on its own object under ``name == "X"`` for the Write's name X: ``{attribute, value, if_changed?}``,
        if_changed where the store is also under ``old != new`` (JobSpec: jobStatus -> stateChangeTime)."""
        sides: dict[DefKey, dict[str, list[dict[str, Any]]]] = {}
        for one in writes:
            if one.role == "setattr-impl" and isinstance(one.scope, DefKey) and one.owner is not None:
                if one.owner not in sides:
                    sides[one.owner] = self._side_writes(one.owner, one.scope, writes)
        if not any(sides.values()):
            return writes
        out = []
        for one in writes:
            owner = one.attribute.owner if one.attribute is not None else None
            if one.via is None and isinstance(owner, DefKey) and one.role is None:
                assert one.attribute is not None
                order = self.mro(owner) or [owner]
                for cls in order:
                    found = sides.get(cls, {}).get(one.attribute.name)
                    if found:
                        one = replace(one, co_writes=tuple(found))
                        break
            out.append(one)
        return out

    def _side_writes(self, cls: DefKey, impl: DefKey, writes: list[Write]) -> dict[str, list[dict[str, Any]]]:
        node = self.view.node_of(impl)
        if not isinstance(node, ast.FunctionDef):
            return {}
        params = [a.arg for a in node.args.args]
        if len(params) < 2:
            return {}
        me, name = params[0], params[1]
        stored = [w for w in writes if w.scope == impl and w.attribute is not None]
        out: dict[str, list[dict[str, Any]]] = {}
        for test in ast.walk(node):
            if not isinstance(test, ast.If):
                continue
            named = _name_equals(test.test, name)
            if named is None:
                continue
            for inner in (node for st in test.body for node in ast.walk(st)):  # the body only: an elif is its own test
                if not isinstance(inner, (ast.Assign, ast.Call)):
                    continue
                for one in stored:
                    if _site_line(one.site) == getattr(inner, "lineno", -1) and one.attribute is not None:
                        changed = _under_change_test(test, inner, me)
                        item: dict[str, Any] = {"attribute": one.attribute, "value": one.value}
                        if changed:
                            item["if_changed"] = True
                        if item not in out.setdefault(named, []):
                            out[named].append(item)
        return out

    # --- one store ---

    def _writes_of(self, module: Any, site: stores.StoreSite, parents: dict[int, ast.AST]) -> list[Write]:
        statement = _statement(site.node, parents)
        try:
            stmt = self.view.statement_of(span_of(module, statement))
        except Exception:  # noqa: BLE001 -- a node the view does not place (synthetic): not read
            return []
        key: Union[StmtKey, SiteKey] = SiteKey(span_of(module, site.node), "call") if isinstance(site.node, ast.Call) else stmt
        func = self.view.function_of(stmt)
        scope: Union[DefKey, ModuleBody] = func if func is not None else ModuleBody(module)
        owner_class = _owner_class(self.view, func)
        if site.unread:
            # R742 2: a form not read -- open on its object's classes; an object not known opens every class
            known = self._classes_of(module, site.receiver, owner_class) if site.receiver is not None else None
            if known is None:
                return [Write(key, scope, None, None, site.kind, WriteValue("runtime"), site.via, "open")]
            return [Write(key, scope, None, None, site.kind, WriteValue("runtime"), site.via, "open", one) for one in known]
        classes = self._classes_of(module, site.receiver, owner_class)
        value = self._value(module, site, owner_class)
        if site.name is not None:
            if classes is None:
                return [Write(key, scope, None, site.name, site.kind, value, site.via)]
            return [Write(key, scope, AttributeKey(owner, site.name), None, site.kind, value, site.via) for owner in classes]
        role, source = self._role(site, func, owner_class)
        if role in ("birth", "pickle-load", "fill") and owner_class is not None and source is not None:
            listed_source = source
            got = self._class_writes(key, scope, site, value, role, owner_class,
                                     lambda cls: _strings(self._constant(cls, listed_source), "item"))  # fmt: skip
            if got is not None:
                return got
            role = "open"
        if role == "open":
            found = self._listed(module, key, scope, site, value, func, owner_class, classes, parents)
            if found is not None:
                return found
        if classes is None:
            return [Write(key, scope, None, None, site.kind, value, site.via, role)]
        return [Write(key, scope, None, None, site.kind, value, site.via, role, owner) for owner in classes]

    def _class_writes(self, key: Union[StmtKey, SiteKey], scope: Union[DefKey, ModuleBody], site: stores.StoreSite,
                      value: WriteValue, role: str, owner_class: DefKey,
                      names_of: Callable[[DefKey], Optional[tuple[str, ...]]]) -> Optional[list[Write]]:  # fmt: skip
        """A store on the method's own object over names that may differ by class: per class the method runs as, a
        Write per name of that class (*names_of*), or an ``open`` Write where its names are not read or it only may be
        below; None where no class's names are read (the store is open, on its own class)."""
        out: list[Write] = []
        read = False
        below, unresolved = self.runs_as(owner_class)
        for cls in below:
            names = names_of(cls)
            if names is None:
                out.append(Write(key, scope, None, None, site.kind, value, site.via, "open", cls))
                continue
            read = True
            out.extend(Write(key, scope, AttributeKey(cls, name), None, site.kind, value, site.via, role) for name in names)
        out.extend(Write(key, scope, None, None, site.kind, value, site.via, "open", cls) for cls in unresolved)
        return out if read else None

    def runs_as(self, cls: DefKey) -> tuple[list[DefKey], list[DefKey]]:
        """The classes a method of *cls* may run as, *cls* first; and those that may be below it (ClassBases.below)."""
        if cls not in self._runs:
            self._runs[cls] = self.bases.below(cls)
        return self._runs[cls]

    def _classes_of(self, module: Any, receiver: Optional[ast.expr], owner_class: Optional[DefKey]) -> Optional[list[Any]]:
        """The classes the object *receiver* may be: the method's own class for self / cls / super() (None), a class
        named, mypy's classes (corpus DefKeys and outside types; Types.store_classes) -- None where none is known, or
        where the type says nothing of the class (FactoryBase._stamp(impl: object), which sets vo by name)."""
        if receiver is None or (isinstance(receiver, ast.Name) and receiver.id in ("self", "cls")):
            return [owner_class] if owner_class is not None else None
        if isinstance(receiver, ast.Name) and receiver.id in self.classes:
            return [self.classes[receiver.id]]
        if self.types is None:
            return None
        try:
            answer = self.types(span_of(module, receiver))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(answer, tuple) or not answer:
            return None
        if any(not isinstance(one, DefKey) and type(one).__name__ != "OutsideType" for one in answer):
            return None
        return list(dict.fromkeys(answer))

    def _value(self, module: Any, site: stores.StoreSite, owner_class: Optional[DefKey]) -> WriteValue:
        """Spec 7.3's WriteValue of the store: what the attribute gets.  An augmented store's is the BinOp of the old
        value and the operand (R740 5a: never the bare operand, which a value fit would read as the value), runtime
        with no Expr where the old value is not an attribute read the view holds; a read of another object's attribute
        is a passthrough where its object's class is one (the store's own rule), else runtime."""
        node = site.value
        if node is None:
            return WriteValue("runtime")
        span = span_of(module, node)
        try:
            expr = self.view.expr_of(span)
        except Exception:  # noqa: BLE001 -- an expression the view does not hold
            return WriteValue("runtime")
        if site.augmented:
            statement = site.node
            if not isinstance(statement, ast.AugAssign) or not isinstance(statement.target, ast.Attribute):
                return WriteValue("runtime")
            try:
                receiver = self.view.expr_of(span_of(module, statement.target.value))
            except Exception:  # noqa: BLE001 -- a receiver the view does not hold
                return WriteValue("runtime")
            old = E.Attribute(receiver, statement.target.attr, None, span_of(module, statement.target))
            return WriteValue("runtime", E.BinOp(type(statement.op).__name__, old, expr, span_of(module, statement)))
        try:
            constant = self.view.constant_value(span)
        except Exception:  # noqa: BLE001
            constant = UNSET
        if constant is not UNSET:
            return WriteValue("literal", expr)
        clocked = _python_clock(expr)
        if clocked is not None:
            return clocked
        if isinstance(expr, E.Attribute) and expr.key is not None:
            return WriteValue("passthrough", expr, expr.key)
        if isinstance(node, ast.Attribute) and isinstance(expr, E.Attribute):
            classes = self._classes_of(module, node.value, owner_class)
            if classes is not None and len(classes) == 1:
                return WriteValue("passthrough", expr, AttributeKey(classes[0], node.attr))
        return WriteValue("runtime", expr)

    def _role(self, site: stores.StoreSite, func: Optional[DefKey],
              owner_class: Optional[DefKey]) -> tuple[str, Optional[str]]:  # fmt: skip
        """The computed-name store's role (R737's conditions) and, for a birth / load / fill, its column list's name."""
        if func is None or owner_class is None:
            return "open", None
        node = self.view.node_of(func)
        if not isinstance(node, ast.FunctionDef):
            return "open", None
        method = func.qualname.rsplit(".", 1)[-1]
        params = [a.arg for a in node.args.args]
        if not params or not _on_self(site, params[0]):
            return "open", None
        name = site.name_expr
        if method == "__setattr__" or method in stores.OBJECT_ALIASES:
            if len(params) > 1 and isinstance(name, ast.Name) and name.id == params[1] and _bound(node, params[1]) == 0:
                return "setattr-impl", None
            return "open", None
        if method == "__init__":
            source = _loop_list(node, site.node, name, params[0], wrapped=False)
            return ("birth", source) if source is not None else ("open", None)
        if method == "__setstate__":
            if not _from_state(site.value, params[1] if len(params) > 1 else None):
                return "open", None
            source = _list_name(node, site.node, name, params[0])
            return ("pickle-load", source) if source is not None else ("open", None)
        if method == "pack":
            from bamboo.codemap.panda.columnmethods import body_hash

            if body_hash(node, owner_class.qualname.rsplit(".", 1)[-1]) not in PACK_HASHES:
                return "open", None
            source = _list_name(node, site.node, name, params[0])
            return ("fill", source) if source is not None else ("open", None)
        return "open", None


    # --- listed (R740) ---

    def _listed(self, module: Any, key: Union[StmtKey, SiteKey], scope: Union[DefKey, ModuleBody],
                site: stores.StoreSite, value: WriteValue, func: Optional[DefKey], owner_class: Optional[DefKey],
                classes: Optional[list[Any]], parents: dict[int, ast.AST]) -> Optional[list[Write]]:  # fmt: skip
        """R740's ``listed``: the stored name exactly a loop variable, bound once in its function, of a loop holding
        the store, over a constant the census reads -- one Write per name; None where any of it fails (open)."""
        name = site.name_expr
        if func is None or not isinstance(name, ast.Name):
            return None
        node = self.view.node_of(func)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or _bound(node, name.id) != 1:
            return None
        loop = _loop_source(node, site.node, name.id)
        if loop is None:
            return None
        source, how = loop
        params = [a.arg for a in node.args.args]
        self_name = params[0] if owner_class is not None and params else None
        if self_name is not None and _on_self(site, self_name):
            assert owner_class is not None
            return self._class_writes(key, scope, site, value, "listed", owner_class,
                                      lambda cls: self._names(module, node, source, how, self_name, [cls], owner_class,
                                                              parents))  # fmt: skip
        as_classes: Optional[list[DefKey]] = None
        if owner_class is not None:
            below, unresolved = self.runs_as(owner_class)
            as_classes = None if unresolved else below
        names = self._names(module, node, source, how, self_name, as_classes, owner_class, parents)
        if names is None:
            return None
        if classes is None:
            return [Write(key, scope, None, one, site.kind, value, site.via, "listed") for one in names]
        return [Write(key, scope, AttributeKey(cls, one), None, site.kind, value, site.via, "listed")
                for cls in classes for one in names]  # fmt: skip

    def _names(self, module: Any, func: ast.AST, source: ast.expr, how: str, self_name: Optional[str],
               as_classes: Optional[list[DefKey]], owner_class: Optional[DefKey],
               parents: dict[int, ast.AST]) -> Optional[tuple[str, ...]]:  # fmt: skip
        """The names a loop over *source* gives (*how*: ``item`` iterates it, ``key`` its keys), or None."""
        if isinstance(source, ast.BinOp) and isinstance(source.op, ast.Add) and how == "item":
            left = self._names(module, func, source.left, how, self_name, as_classes, owner_class, parents)
            right = self._names(module, func, source.right, how, self_name, as_classes, owner_class, parents)
            return None if left is None or right is None else tuple(dict.fromkeys(left + right))
        values = self._values(module, func, source, self_name, as_classes, owner_class, parents)
        if values is None:
            return None
        out: list[str] = []
        for one in values:
            got = _strings(one, how)
            if got is None:
                return None
            out.extend(got)
        return tuple(dict.fromkeys(out))

    def _values(self, module: Any, func: ast.AST, source: ast.expr, self_name: Optional[str],
                as_classes: Optional[list[DefKey]], owner_class: Optional[DefKey],
                parents: dict[int, ast.AST]) -> Optional[list[Any]]:  # fmt: skip
        """The constant(s) *source* is: a display; a class constant through the method's own object (each class in
        *as_classes*), a class named, or an object of known classes (each and every class below); a module constant
        (R740 3) -- None where any is not read."""
        if isinstance(source, (ast.Tuple, ast.List, ast.Dict, ast.Set)):
            found = display_value(source)
            return None if found is NOT_READ else [found]
        if isinstance(source, ast.Attribute):
            receiver = source.value
            owners: Optional[list[DefKey]]
            if self_name is not None and isinstance(receiver, ast.Name) and receiver.id == self_name:
                owners = as_classes
            elif isinstance(receiver, ast.Name) and receiver.id in self.classes and not _local(func, receiver.id):
                owners = [self.classes[receiver.id]]
            else:
                got = self._classes_of(module, receiver, owner_class)
                if got is None or any(not isinstance(one, DefKey) for one in got):
                    return None
                owners = []
                for one in got:
                    below, unresolved = self.runs_as(one)
                    if unresolved:
                        return None
                    owners.extend(below)
            if owners is None:
                return None
            out = []
            for one in owners:
                found = self._constant(one, source.attr)
                if found is None:
                    return None
                out.append(found)
            return out
        if isinstance(source, ast.Name):
            found = self._module_constant(module, func, source.id, parents)
            return None if found is None else [found]
        return None

    def _constant(self, cls: DefKey, name: str) -> Any:
        return self.constant(cls, name) if self.constant is not None else None

    def _module_constant(self, module: Any, func: ast.AST, name: str, parents: dict[int, ast.AST]) -> Any:
        """A module constant read by R740 3: the name no binding of the function or an enclosing one; bound once at the
        module's level, by a one-target assignment of a literal; no ``global`` of it in the module; no attribute
        store of the name anywhere (``mod.name = ...``); a mutable one read-only everywhere (R740 2, its
        ``from ... import`` aliases too).  None where any fails."""
        tree = self.trees.get(module)
        if tree is None:
            return None
        scope: Optional[ast.AST] = func
        while scope is not None:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and _local(scope, name):
                return None
            scope = parents.get(id(scope))
        binds, assigns = _module_bindings(tree, name)
        if len(binds) != 1 or len(assigns) != 1 or assigns[0].targets[0] is not binds[0]:
            return None
        if any(isinstance(n, ast.Global) and name in n.names for n in ast.walk(tree)):
            return None
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in tree.body):
            return None
        if name in self._store_names():
            return None
        found = display_value(assigns[0].value)
        if found is NOT_READ:
            return None
        if isinstance(found, (list, dict, set)) and not (self.read_only is not None and self.read_only(name)):
            return None
        return found

    def _store_names(self) -> set[str]:
        """The names every attribute store of the corpus writes as a constant (the shared reader)."""
        if self._stored is None:
            self._stored = {site.name for tree in self.trees.values() for site in stores.store_sites(tree)
                            if site.name is not None}  # fmt: skip
        return self._stored


#: What display_value gives for an expression it does not read.
NOT_READ = object()


def display_value(node: ast.expr) -> Any:
    """A constant display's value: a literal; else a dict display whose keys are all string literals, by its keys (its
    values never read: None); else NOT_READ."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys):
        return dict.fromkeys(k.value for k in node.keys)  # type: ignore[union-attr]
    return NOT_READ


def _strings(value: Any, how: str) -> Optional[tuple[str, ...]]:
    """The names a loop over *value* gives: a dict's keys; a tuple's / list's items where *how* is ``item``; each a
    string, else None."""
    if isinstance(value, dict):
        items = list(value)
    elif isinstance(value, (tuple, list)) and how == "item":
        items = list(value)
    else:
        return None
    return tuple(items) if all(isinstance(one, str) for one in items) else None


def _loop_source(func: ast.AST, store: ast.AST, name: str) -> Optional[tuple[ast.expr, str]]:
    """The iterable of the for loop of *func* whose body holds *store* and whose target binds *name*, and how the
    name comes off it: ``for V in X`` (item; a dict's keys), ``for i, V in enumerate(X)`` (item), ``for V, v in
    X.items()`` and ``for V in X.keys()`` (key)."""
    for node in ast.walk(func):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if not any(one is store for st in node.body for one in ast.walk(st)):
            continue
        target, it = node.target, node.iter
        call = it if isinstance(it, ast.Call) and not it.keywords else None
        if isinstance(target, ast.Name) and target.id == name:
            if call is not None and isinstance(call.func, ast.Attribute) and call.func.attr == "keys" and not call.args:
                return call.func.value, "key"
            return it, "item"
        if isinstance(target, ast.Tuple) and len(target.elts) == 2 and call is not None:
            first, second = target.elts
            if (isinstance(second, ast.Name) and second.id == name and isinstance(call.func, ast.Name)
                    and call.func.id == "enumerate" and len(call.args) == 1):  # fmt: skip
                return call.args[0], "item"
            if (isinstance(first, ast.Name) and first.id == name and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "items" and not call.args):  # fmt: skip
                return call.func.value, "key"
    return None


def _local(func: ast.AST, name: str) -> bool:
    """Whether *name* is *func*'s own (a parameter, bound in it, or declared global / nonlocal there)."""
    args = getattr(func, "args", None)
    if args is not None:
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs, *([args.vararg] if args.vararg else []),
                 *([args.kwarg] if args.kwarg else [])]  # fmt: skip
        if any(one.arg == name for one in every):
            return True
    return _bound(func, name) > 0 or any(
        isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names for n in ast.walk(func)
    )


def _module_bindings(tree: ast.Module, name: str) -> tuple[list[ast.AST], list[ast.Assign]]:
    """*name*'s bindings at *tree*'s module level (functions', classes' and comprehensions' own scopes left out), and
    its one-target assignments among them."""
    binds: list[ast.AST] = []
    assigns: list[ast.Assign] = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if child.name == name:
                    binds.append(child)
                continue
            if isinstance(child, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            if isinstance(child, ast.Name) and child.id == name and not isinstance(child.ctx, ast.Load):
                binds.append(child)
            elif isinstance(child, (ast.Import, ast.ImportFrom)) and any(
                (one.asname or one.name.split(".")[0]) == name for one in child.names
            ):
                binds.append(child)
            if (isinstance(child, ast.Assign) and len(child.targets) == 1 and isinstance(child.targets[0], ast.Name)
                    and child.targets[0].id == name):  # fmt: skip
                assigns.append(child)
            visit(child)

    visit(tree)
    return binds, assigns


def _site_line(site: Any) -> int:
    """A WriterKey's first line: a SiteKey's span's, a StmtKey's own."""
    span = site.span if isinstance(site, SiteKey) else site
    return int(getattr(span, "line", -1))


def _name_equals(test: ast.expr, name: str) -> Optional[str]:
    """``name == "X"`` (either side) -> X."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Name) and left.id == name and isinstance(right, ast.Constant) and isinstance(right.value, str):
            return right.value
        if isinstance(right, ast.Name) and right.id == name and isinstance(left, ast.Constant) and isinstance(left.value, str):
            return left.value
    return None


def _under_change_test(outer: ast.If, node: ast.AST, me: str) -> bool:
    """Whether *node* sits, inside *outer*, under an ``if a != b`` test (the old value against the new)."""
    for one in ast.walk(outer):
        if (isinstance(one, ast.If) and isinstance(one.test, ast.Compare) and len(one.test.ops) == 1
                and isinstance(one.test.ops[0], ast.NotEq) and any(inner is node for inner in ast.walk(one))):  # fmt: skip
            return True
    return False


class CoWrites:
    """The co-writes view over a build's Writes (R760 1, the querier's 3.15 answer): an SQL Write's are the Writes
    with the same statement and the same table; an assign / setattr Write's are its co_writes (its class's
    ``__setattr__`` side writes)."""

    def __init__(self, writes: Iterable[Write]) -> None:
        self.by_statement: dict[tuple[Any, Any], list[Write]] = {}
        for one in writes:
            if one.statement is not None:
                self.by_statement.setdefault((one.statement, one.table), []).append(one)

    def of(self, write: Write) -> list[Any]:
        if write.statement is not None:
            return [one for one in self.by_statement.get((write.statement, write.table), []) if one is not write]
        return list(write.co_writes)


#: The calls that read the Python clock (by their last two names), each with its ClockUse clock (spec 11.1 ClockUse,
#: R764 1: local-utc, a UTC time off the machine's clock; local, the machine's own zone).  time.time is none: an
#: epoch's seconds bound nothing a column holds.
PY_CLOCKS = {"naive_utcnow": "local-utc", "datetime.utcnow": "local-utc",
             "datetime.now": "local", "datetime.today": "local", "date.today": "local"}  # fmt: skip


def _python_clock(expr: E.Expr) -> Optional[WriteValue]:
    """A clock call's value, or one plus / minus a term (the term its ``offset``), else None."""

    def clock_of(one: E.Expr) -> Optional[str]:
        if not isinstance(one, E.Call) or one.args:
            return None
        try:
            name = E.render(one.func)
        except Exception:  # noqa: BLE001 -- a callee render cannot spell
            return None
        return PY_CLOCKS.get(".".join(name.split(".")[-2:])) or PY_CLOCKS.get(name)

    clock = clock_of(expr)
    if clock is not None:
        return WriteValue("runtime", expr, clock=clock)
    if isinstance(expr, E.BinOp) and expr.op in ("Add", "Sub"):
        clock = clock_of(expr.left)
        if clock is not None:
            offset = expr.right if expr.op == "Add" else E.UnaryOp("USub", expr.right)
            return WriteValue("runtime", expr, clock=clock, offset=offset)
    return None


def _on_self(site: stores.StoreSite, self_name: str) -> bool:
    """Whether *site* stores on the method's own object (its first parameter, or ``super()``)."""
    return site.receiver is None or (isinstance(site.receiver, ast.Name) and site.receiver.id == self_name)


def _from_state(value: Optional[ast.expr], state: Optional[str]) -> bool:
    """Whether a load's stored value is the state parameter's (``state[i]``) or a constant."""
    return isinstance(value, ast.Constant) or (
        isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == state
    )


def _bound(func: ast.AST, name: str) -> int:
    """How many times *func*'s body binds *name* (its parameters left out)."""
    return sum(1 for n in ast.walk(func) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store))


def _self_list(node: ast.expr, self_name: str) -> Optional[str]:
    """``self.<list>``'s list name."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == self_name:
        return node.attr
    return None


def _loop_list(func: ast.AST, store: ast.AST, name: Optional[ast.expr], self_name: str, wrapped: bool) -> Optional[str]:
    """The column list a for loop of *func* holding *store* iterates with *name* -- bound nowhere else -- as its
    target: ``for V in self.<list>``; and where *wrapped*, ``for i, V in enumerate(self.<list>)``."""
    if not isinstance(name, ast.Name) or _bound(func, name.id) != 1:
        return None
    for node in ast.walk(func):
        if not isinstance(node, ast.For) or not any(one is store for one in ast.walk(node)):
            continue
        target, it = node.target, node.iter
        if isinstance(target, ast.Name) and target.id == name.id:
            source = _self_list(it, self_name)
            if source is not None:
                return source
        if (wrapped and isinstance(target, ast.Tuple) and len(target.elts) == 2 and isinstance(target.elts[1], ast.Name)
                and target.elts[1].id == name.id and isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                and it.func.id == "enumerate" and len(it.args) == 1 and not it.keywords):  # fmt: skip
            source = _self_list(it.args[0], self_name)
            if source is not None:
                return source
    return None


def _list_name(func: ast.AST, store: ast.AST, name: Optional[ast.expr], self_name: str) -> Optional[str]:
    """The column list the stored name is an item of: ``self.<list>[i]``, a local bound once to it, or a loop's
    target over it (``enumerate`` too)."""
    if isinstance(name, ast.Subscript):
        return _self_list(name.value, self_name)
    if not isinstance(name, ast.Name):
        return None
    if _bound(func, name.id) == 1:
        for node in ast.walk(func):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == name.id and isinstance(node.value, ast.Subscript)):  # fmt: skip
                return _self_list(node.value.value, self_name)
    return _loop_list(func, store, name, self_name, wrapped=True)


def _statement(node: ast.AST, parents: dict[int, ast.AST]) -> ast.AST:
    """The statement holding *node* (a call's own statement)."""
    while not isinstance(node, ast.stmt):
        parent = parents.get(id(node))
        if parent is None:
            return node
        node = parent
    return node


def _owner_class(view: Any, func: Optional[DefKey]) -> Optional[DefKey]:
    """The class whose method *func* is (``C.m``'s ``C``), by the index's own key, a nested class's too; else None."""
    record = view.index.records.get(func) if func is not None else None
    return record.cls if record is not None else None


# --- writers_of (11.3) ---


@dataclass(frozen=True)
class Writers:
    """writers_of's answer: the Writes, whether they are all, the premises it rests on, and those of them whose census
    found a store or text that may write the attribute (each makes the answer not complete).  *complete* is false
    exactly where one of :attr:`open_writes`, :attr:`opened`, :attr:`unresolved` and :attr:`written_outside` names
    why."""

    writes: tuple[Write, ...]
    complete: bool
    premises: tuple[str, ...]
    opened: tuple[str, ...] = ()
    #: the classes that make it not complete by the class order (R755 4): those of the family whose MRO is not read (a
    #: base outside the corpus, or not surely one class), and those that may be below the attribute's class
    unresolved: tuple[Any, ...] = ()
    #: the tables (lowered) the SQL Writes were read on, the SpecColumn records': moving_off reads the DELETEs on them
    tables: frozenset[str] = frozenset()
    #: the Writes that make it not complete, each also among *writes*: a write of a table not read, or of one the DDL
    #: does not create (*undeclared*), an SQL Write with no column read, a store of the name on an object of no known
    #: class, a computed-name store
    open_writes: tuple[Write, ...] = ()
    #: the assumptions no census checks, as (key, verdict) pairs, each assumed (core.census.ASSUMED; R1658): the
    #: classes below are all in the corpus (core.classes); and, where a store of the name was left out for its object's
    #: class, that the object is of that class -- a method's first parameter of its method's, any other as mypy types it
    #: And that no other database client writes the rows of a table read here (panda.ddlwriters)
    assumed: tuple[tuple[str, str], ...] = ()
    #: the tables among *tables* whose rows some other client writes (ddlwriters.written_outside)
    written_outside: tuple[str, ...] = ()
    #: the write premises nothing checked: the reader was given none of them, or not this one.  ``opened`` then says
    #: :data:`NOT_CHECKED`, never the key, which would read as a premise found broken
    unchecked: tuple[str, ...] = ()
    #: the tables the corpus writes that the DDL does not create (ddlwriters.Outside): any class's rows may be in one.
    #: moving_off reads the DELETEs on them
    undeclared: frozenset[str] = frozenset()

    @property
    def statements_open(self) -> tuple[str, ...]:
        """Why the SQL Writes among *writes* are not surely every statement that writes the row
        (:data:`STATEMENT_CAUSES`).  A store of a name or on a class not read is no cause: a store reaches the row
        through an SQL Write."""
        said = {
            WRITTEN_OUTSIDE: bool(self.written_outside), OUTSIDE_UNKNOWN: OUTSIDE_NOT_READ in self.opened,
            SQL_UNREAD: SQL_NOT_READ in self.opened,
            OPEN_SQL_WRITE: any(one.statement is not None for one in self.open_writes),
            UNRESOLVED_CLASS: bool(self.unresolved),
            NO_WALKED_PAST_SQL: NO_WALKED_PAST_SQL in (*self.opened, *self.unchecked),
        }  # fmt: skip
        return tuple(one for one in STATEMENT_CAUSES if said[one])

    @property
    def statements_complete(self) -> bool:
        """Whether the SQL Writes among *writes* are every statement that writes the row, under *assumed*."""
        return not self.statements_open

    @property
    def statements_assumed(self) -> tuple[tuple[str, str], ...]:
        """The pairs of *assumed* a claim of which statement wrote the row rests on: it rests on no store."""
        return tuple(one for one in self.assumed if one[0] not in STORE_KEYS)

    @property
    def values_open(self) -> tuple[str, ...]:
        """Why *writes* are not surely every Write a value of the attribute may come from (:func:`values_open`); empty
        exactly where *complete*."""
        return values_open(self.statements_open, self.open_writes, (*self.opened, *self.unchecked))


#: The pack bodies the census has read (pins s and j: M2 walk 16 / 18), by body hash.
PACK_HASHES = frozenset({"a9ecdf61", "1c3b866d", "f5d55181", "4c63b926", "f6dfc2ae", "98cdf1f4"})

#: The premises writers_of rests on, checked by the build's census (panda/premises.py; the stamp's write-premises).
PREMISES = tuple(premises_mod.TEXTS)

#: The assumed key a store left out of writers_of's answer rests on (R1658): its object is of the class mypy gives it.
STORE_OBJECT_AS_TYPED = "store-object-as-typed"
ASSUMED_TEXTS = {
    STORE_OBJECT_AS_TYPED:
        "the object of a store is, when Python runs it, of a class mypy gives the expression, or of a subclass.  mypy"
        " takes it from the annotations of parameters, returns, variables and attributes, from typeshed's stubs or a "
        "package's own annotations for calls outside the corpus, and from what it infers from those.  Python checks "
        "none of them: a wrong annotation or stub, a cast, an Any passed on the way, a base a class has only for the "
        "type checker, or a '# type: ignore' would break it",
}  # fmt: skip
#: The assumed keys that speak of a store's object: a claim of where a value came from rests on them, one of which
#: statement wrote the row does not.
STORE_KEYS = (SELF_IS_ITS_CLASS, STORE_OBJECT_AS_TYPED)
#: writers_of's cause where it is not given every one of the census's premises: nothing checked the one left out.
NOT_CHECKED = "premises not checked"
#: writers_of's cause where SQL Writes are there but it is not given the tables to read them by (M2 step 3).
SQL_NOT_READ = "sql writes not read"
#: writers_of's cause where it is not known whether some other client writes a table of A's (R1668 1, R1673 1).
OUTSIDE_NOT_READ = "tables written from outside not read"
#: Why the statements of an answer are not every one that writes the row (Writers.statements_open; closed, in this
#: order): a table some other client writes; a table no corpus statement inserts into where the fragment holds no
#: archive facts, so that it is not known whether the archive's jobs or some other client make its rows; no SQL Write
#: read; an SQL Write of a table or a column not read; a class that may be of the family; a walked-past file's text, by
#: its premise's own key.
NO_WALKED_PAST_SQL = premises_mod.NO_WALKED_PAST_SQL
WRITTEN_OUTSIDE, OUTSIDE_UNKNOWN, SQL_UNREAD, OPEN_SQL_WRITE, UNRESOLVED_CLASS, _ = STATEMENT_CAUSES = (
    "written-outside", "outside-not-read", "sql-not-read", "open-sql-write", "unresolved-class",
    NO_WALKED_PAST_SQL)  # fmt: skip
#: What more keeps the values open (Writers.values_open): a store of a name on an object of no known class, of a
#: computed name, or of a form not read; then the key of each write premise found broken for the attribute.
OPEN_STORE = "open-store"


def values_open(statements_open: Iterable[str], open_writes: Iterable[Write], opened: Iterable[str]) -> tuple[str, ...]:
    """The causes of :data:`STATEMENT_CAUSES` in *statements_open*, then :data:`OPEN_STORE` where one of *open_writes*
    is a store, then the write premises in *opened* (those not checked too) no cause before names, in their order: the
    one list a claim of where a value came from reads (R1693, R1694)."""
    stores = [OPEN_STORE] if any(one.statement is None for one in open_writes) else []
    found = set(opened)
    return (*statements_open, *stores, *(key for key in PREMISES if key in found and key != NO_WALKED_PAST_SQL))


#: The SQL Write kinds that write rows (spec 11.1): exit keeps' writers read them (M2 item 87).
ROW_WRITES = ("insert", "copy", "update", "delete", "merge")

#: The roles that are no Write of writers_of's answer (R741 2): the class's own store mechanism (its callers' stores
#: are the Writes), the pickle hop's same state put back, and a row loaded onto the object (M2b's Fill).  They stay in
#: the dump and keep nothing open.
NOT_WRITERS = ("setattr-impl", "pickle-load", "fill")


def on_tables(one: Write, tables: set[str], undeclared: Collection[str] = ()) -> Optional[bool]:
    """Whether the SQL Write *one* writes a row of one of *tables* (lowered names): True or False, or None where its
    table is not read -- a hole no parameter's default fills (panda.sqlwrites): any table, so writers_of reads it as
    a writer of every class's columns, and moving_off a DELETE of it as one on A's table (R768, R770 3) -- or is of
    *undeclared*: the DDL that says which class's rows a table keeps does not have it."""
    name = getattr(one.table, "name", None)
    if name is None or (name not in tables and name in undeclared):
        return None
    return name in tables


def writers_of(writes: Iterable[Write], attribute: AttributeKey, mro: Callable[[DefKey], Optional[list[DefKey]]],
               runs_as: Optional[Callable[[DefKey], tuple[list[DefKey], list[DefKey]]]] = None,
               premises: Optional[Iterable[premises_mod.Premise]] = None,
               columns: Optional[SpecColumns] = None,
               outside: Optional[ddlwriters.Outside] = None) -> Writers:  # fmt: skip
    """The Writes of *attribute* (v0.45 11.3; R741 2, R742 1).  An object of the attribute's class may be of a corpus
    class below it (*runs_as*: WriteBuilder.runs_as), so the classes read are the MROs of the class and of each class
    below it; then the Writes whose attribute is the name on one of them; a store of no known class with the name; an
    ``open`` computed-name store of one of them or of none known.  Not complete where one of the last two is there, or
    an MRO is not read (core.bases.ClassBases.order), or a class may be below without surely being so
    (ClassBases.below).  Without *runs_as* the classes below a corpus class are not known: not complete (R744 1); the
    owner is then in ``unresolved`` (R756).  *columns* (M3 row 1): the SpecColumn records; an SQL Write comes in where
    its table is one the family's rows are in, or a side table keeping this attribute's value, and its column is the
    attribute's name, or with no column where it is open (it may write any column: not complete). A side table's
    other columns are its own row's, and its key names the class's row (panda.speccolumns): no writers of A. A
    DELETE is moving_off's, not a writer (R760 8). Without *columns* the SQL Writes are not read: not complete, "sql
    writes not read" in ``opened``. *premises*: the build's census (panda/premises.py); a premise whose hit may
    write the attribute makes it not complete, and is named in ``opened``; without them, or without one of the three,
    nothing checked it: not complete, "premises not checked" in ``opened`` (step 2b, v0.45.32). A ``setattr-impl`` /
    ``pickle-load`` / ``fill`` Write is none of them; birth and listed Writes come in by their attribute, or by their
    name where their class is not known.  *outside*
    (ddlwriters.written_outside): the tables whose rows some other client writes; where one of them holds A the Writes
    are not all; and the tables the DDL does not create, a Write of which may be of A where it writes a column of A's
    name, or none that is read (``open_writes``).  Where it is not known of a table of A -- the fragment holds no
    archive facts, or *outside* is not given -- not complete either, "tables written from outside not read" in
    ``opened``."""
    owner = attribute.owner
    below: list[Any] = [owner]
    open_writes: list[Write] = []  # each may be of the attribute, or not
    unread: list[Any] = []
    if isinstance(owner, DefKey):
        if runs_as is None:
            unread.append(owner)  # its classes below are not known (R756)
        else:
            below, unresolved = runs_as(owner)
            unread.extend(unresolved)
    family: set[Any] = set()
    for one in below:
        order = mro(one) if isinstance(one, DefKey) else [one]
        if order is None:
            unread.append(one)
            family.add(one)
        else:
            family.update(order)
    found: list[Write] = []
    left_out = False  # a store that would count were its object of another class than it is read as
    tables: Optional[set[str]] = None
    if columns is not None:
        tables = columns.tables_of((one for one in family if isinstance(one, DefKey)), attribute.name)
    sql_unread = False
    undeclared = outside.undeclared if outside is not None else frozenset()
    for one in writes:
        if one.role in NOT_WRITERS:
            continue
        if one.statement is not None:  # an SQL Write
            if tables is None:
                sql_unread = True
                continue
            on = on_tables(one, tables, undeclared)
            if on is False or one.kind == "delete":
                continue  # another table's; a delete ends the row: moving_off's, not A's writer (R760 8)
            if on is None and one.table is not None and one.columns and all(
                    getattr(col, "column", None) != attribute.name.lower() for col in one.columns):  # fmt: skip
                continue  # whosever rows the table keeps, this writes another column
            if on is None:
                found.append(one)  # a table not read: any table, so any column (the querier's step 3 note, R768)
                open_writes.append(one)
                continue
            if one.columns:
                if any(getattr(col, "column", None) == attribute.name.lower() for col in one.columns):
                    found.append(one)
            else:
                found.append(one)  # open: any column of its table
                open_writes.append(one)
            continue
        if one.attribute is not None:
            if one.attribute.name == attribute.name:
                if one.attribute.owner in family:
                    found.append(one)
                else:
                    left_out = True
        elif one.name is not None:
            if one.name == attribute.name:
                found.append(one)
                open_writes.append(one)
        elif one.role in (None, "open"):
            if one.owner is None or one.owner in family:
                found.append(one)
                open_writes.append(one)
            else:
                left_out = True
    checked = tuple(premises or ())
    opened = tuple(premises_mod.opening(checked, attribute.name, owner, family))
    unchecked = tuple(key for key in PREMISES if key not in {one.premise for one in checked})
    if unchecked:
        opened = (*opened, NOT_CHECKED)
    if sql_unread:
        opened = (*opened, SQL_NOT_READ)
    if tables and (outside is None or tables & outside.unknown):
        opened = (*opened, OUTSIDE_NOT_READ)
    elsewhere = tuple(sorted(tables & outside.tables)) if tables and outside is not None else ()
    assumed = ([SUBCLASSES_IN_CORPUS] if isinstance(owner, DefKey) else []) + (
        [SELF_IS_ITS_CLASS, STORE_OBJECT_AS_TYPED] if left_out else []) + (
        [ddlwriters.ROWS_WRITTEN_BY_CORPUS] if tables else [])  # fmt: skip
    return Writers(tuple(found), not (open_writes or opened or unread or elsewhere), PREMISES, opened,
                   tuple(dict.fromkeys(unread)), frozenset(tables or ()), tuple(open_writes),
                   tuple((key, ASSUMED) for key in assumed), elsewhere, unchecked, undeclared)  # fmt: skip


# --- JSON ---


def write_json(write: Write, table: Optional[Any] = None) -> dict[str, Any]:
    """*write* as the dump writes it (spec 11.1 with v0.45.1's asks: ``name``, ``owner``, ``role``); a module as its
    number in *table* where one is given."""

    from bamboo.codemap.sql import keys as sql_keys

    def key(one: Any) -> Any:
        if isinstance(one, (sql_keys.TableKey, sql_keys.ColumnKey, sql_keys.StatementKey)):
            return sql_keys.to_json(one, table)
        return to_json(one, table)

    def value_json(value: WriteValue) -> dict[str, Any]:
        found: dict[str, Any] = {"kind": value.kind}
        if value.value is not None:
            found["value"] = E.to_json(value.value)
        if value.attr is not None:
            found["attr"] = key(value.attr)
        if value.bind is not None:
            found["bind"] = value.bind
        if value.clock is not None:
            found["clock"] = value.clock
        if value.offset is not None:
            found["offset"] = E.to_json(value.offset)
        if value.bind_values is not None:
            found["bind_values"] = {"values": [E.to_json(one) for one in value.bind_values.values],
                                    "closed": value.bind_values.closed, "by": value.bind_values.by}  # fmt: skip
            if value.bind_values.kept:
                found["bind_values"]["kept"] = [E.to_json(one) for one in value.bind_values.kept]
            if value.bind_values.premises:
                found["bind_values"]["premises"] = list(value.bind_values.premises)
        return found

    def entry_json(one: Any) -> Any:
        if not isinstance(one, PersistedEntry):
            return one
        return {"statement": key(one.statement), "hops": list(one.hops),
                "value": {"kind": one.kind, "transforms": list(one.transforms)}, "may": one.may}  # fmt: skip

    def open_json(one: dict[str, Any]) -> dict[str, Any]:
        # spec v0.45.12 PersistedOpen: a closed cause name and the Span it opens at; not-read-yet has no `at`
        return {"cause": one["cause"], **({"at": key(one["at"])} if "at" in one else {})}

    def co_write_json(item: dict[str, Any]) -> dict[str, Any]:
        found = {"attribute": key(item["attribute"]), "value": value_json(item["value"])}
        if item.get("if_changed"):
            found["if_changed"] = True
        return found

    out: dict[str, Any] = {
        "site": key(write.site),
        "scope": key(write.scope),
        "kind": write.kind,
        "many": write.many,
        "value": value_json(write.value),
        "columns": [key(one) for one in write.columns],
        "co_writes": [co_write_json(one) for one in write.co_writes],
        "records_history": [key(one) for one in write.records_history],
        "persisted_by": [entry_json(one) for one in write.persisted_by],
        "persisted_open": [open_json(one) for one in write.persisted_open],
    }
    if write.statement is not None:
        out["statement"] = key(write.statement)
    if write.if_changed:
        out["if_changed"] = True
    if write.changed_set:
        out["changed_set"] = True
    if write.runs_at is not None:
        out["runs_at"] = key(write.runs_at)

    if write.attribute is not None:
        out["attribute"] = key(write.attribute)
    elif write.name is not None:
        out["name"] = write.name
    if write.owner is not None:
        out["owner"] = key(write.owner)
    if write.via is not None:
        out["via"] = write.via
    if write.role is not None:
        out["role"] = write.role
    if write.table is not None:
        out["table"] = key(write.table)
    return out


#: The fields of a Write's JSON: always there, and only where the Write has one.
_WRITE_FIELDS = frozenset({"site", "scope", "kind", "many", "value", "columns", "co_writes", "records_history",
                           "persisted_by", "persisted_open"})  # fmt: skip
_WRITE_OPTIONAL = frozenset({"statement", "if_changed", "changed_set", "runs_at", "attribute", "name", "owner", "via",
                             "role", "table"})  # fmt: skip
_VALUE_FIELDS = frozenset({"value", "attr", "bind", "clock", "offset", "bind_values"})


def write_from_json(value: Mapping[str, Any], table: Optional[Any] = None) -> Write:
    """The Write *value* writes (:func:`write_json`'s inverse; M3 row 2): equal, field by field, to the one written.
    Raises :class:`~bamboo.codemap.core.keys.KeyFormError` on a missing or an unknown field: a record of another form
    is not read on."""
    from bamboo.codemap.sql import keys as sql_keys

    def known(held: Mapping[str, Any], needed: frozenset[str], optional: frozenset[str], what: str) -> None:
        if not needed <= set(held) <= needed | optional:
            raise KeyFormError(f"a Write's {what}: fields {sorted(set(held) ^ needed)}")

    def attribute(held: Any) -> AttributeKey:
        made = from_json(held, "AttributeKey", table)
        assert isinstance(made, AttributeKey)
        return made

    def site_key(held: Any) -> SiteKey:
        made = from_json(held, "SiteKey", table)
        assert isinstance(made, SiteKey)
        return made

    def constant(held: Any) -> E.Constant:
        made = E.from_json(held)
        if not isinstance(made, E.Constant):
            raise KeyFormError(f"a bind's value is a Constant, not {type(made).__name__}")
        return made

    def write_value(held: Mapping[str, Any]) -> WriteValue:
        known(held, frozenset({"kind"}), _VALUE_FIELDS, "value")
        listed = held.get("bind_values")
        if listed is not None:
            known(listed, frozenset({"values", "closed", "by"}), frozenset({"kept", "premises"}), "bind_values")
        return WriteValue(
            held["kind"], E.from_json(held["value"]) if "value" in held else None,
            attribute(held["attr"]) if "attr" in held else None, held.get("bind"), held.get("clock"),
            E.from_json(held["offset"]) if "offset" in held else None,
            BindValues(tuple(constant(one) for one in listed["values"]), listed["closed"], listed["by"],
                       tuple(constant(one) for one in listed.get("kept", ())), tuple(listed.get("premises", ())))
            if listed is not None else None,
        )  # fmt: skip

    def entry(held: Mapping[str, Any]) -> PersistedEntry:
        known(held, frozenset({"statement", "hops", "value", "may"}), frozenset(), "persisted_by")
        return PersistedEntry(sql_keys.from_json(held["statement"], "StatementKey", table), tuple(held["hops"]),
                              held["value"]["kind"], tuple(held["value"]["transforms"]), held["may"])  # fmt: skip

    def opened(held: Mapping[str, Any]) -> dict[str, Any]:
        known(held, frozenset({"cause"}), frozenset({"at"}), "persisted_open")
        return {"cause": held["cause"], **({"at": from_json(held["at"], "Span", table)} if "at" in held else {})}

    def co_write(held: Mapping[str, Any]) -> dict[str, Any]:
        known(held, frozenset({"attribute", "value"}), frozenset({"if_changed"}), "co_writes")
        made: dict[str, Any] = {"attribute": attribute(held["attribute"]), "value": write_value(held["value"])}
        if "if_changed" in held:
            made["if_changed"] = held["if_changed"]
        return made

    known(value, _WRITE_FIELDS, _WRITE_OPTIONAL, "record")
    site = from_json(value["site"], "SiteKey" if "span" in value["site"] else "StmtKey", table)
    scope = from_json(value["scope"], "Scope", table)
    assert isinstance(site, (SiteKey, Span)) and isinstance(scope, (DefKey, ModuleBody))
    return Write(
        site, scope, attribute(value["attribute"]) if "attribute" in value else None, value.get("name"), value["kind"],
        write_value(value["value"]), value.get("via"), value.get("role"),
        from_json(value["owner"], "Owner", table) if "owner" in value else None, value["many"],
        tuple(sql_keys.from_json(one, "ColumnKey", table) for one in value["columns"]),
        sql_keys.from_json(value["table"], "TableKey", table) if "table" in value else None,
        tuple(co_write(one) for one in value["co_writes"]),
        tuple(site_key(one) for one in value["records_history"]),
        tuple(entry(one) for one in value["persisted_by"]), tuple(opened(one) for one in value["persisted_open"]),
        sql_keys.from_json(value["statement"], "StatementKey", table) if "statement" in value else None,
        value.get("if_changed", False), site_key(value["runs_at"]) if "runs_at" in value else None,
        value.get("changed_set", False),
    )  # fmt: skip


def counts(writes: Iterable[Write]) -> dict[str, int]:
    """The build log's tally: Writes by kind, by how the class came (attribute / name only / owner only / none), by
    role."""
    found: dict[str, int] = {}
    for one in writes:
        how = "attribute" if one.attribute is not None else "name" if one.name is not None else (
            "owner" if one.owner is not None else "none")  # fmt: skip
        for tag in (f"kind={one.kind}", f"class={how}", f"role={one.role or '-'}"):
            found[tag] = found.get(tag, 0) + 1
    return dict(sorted(found.items()))
