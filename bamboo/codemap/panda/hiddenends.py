"""The calls that may end the transaction of the function making them (R1864 - R1870; design_v37 d2 section 1).

A commit ends whatever transaction its connection holds, and every method of one DBProxy object runs on one connection:
``insertNewJob``'s inserts are committed half-way where ``setScoreSiteToEs`` comes to ``load_resource_types``, whose
``use_commit`` stays True.  The transactions record (:mod:`panda.transactions`) names a function's own commit and
rollback calls; here are the calls that lead to one:

- the callee is where the call record places the call -- where the record leaves it open, or closes it at the database
  (a statement runner's, ``querySQLS``), any def of its name --, a method of a class that **one object may be of
  together with the caller's**: some class is at or below both;
- it commits or rolls back, in its own body or by a call of its own, on a way that the constants handed to it leave
  open: ``use_commit=False`` shuts ``if use_commit:``, and is followed on into the callee's own calls;
- it **may** end the transaction there: no other test is read.

A def inside the function, a lambda in it, and a method read as a value (``retry(self.load)``) run on the same object:
one that may end the transaction does wherever the function names it.  And a call that hands the object on (``self``, a
``conn``, a ``cur``) may end it too, unless what takes it is read here: a method of the one object that takes it under
one of those names, or a function that only calls its methods, as ``get_entity_module(self)`` does (R1870).

**Code that runs with no call written** may end it too.  A ``with`` on an object, and an attribute of one read or
stored, stand in the source, and the record holds a site for each where a class of the files defines the method: where
it is placed, the method placed there counts, and where it is left open every method of that name, each by the rule of
the one object above.  ``__exit__`` ends it where the ``with`` is left.  Every other special method -- an operator's, a
comparison's, an item's, a loop's, a key's, a test's, a text's, ``del``'s, a finalizer -- Python may run where nothing
says so, a list that sorts its items for one: one of the object, or of the files' wrapper of its connection or cursor,
that may end the transaction may do so **at any statement** (:meth:`HiddenEnds._anywhere`).  So may a finalizer, or a
descriptor's method, which is handed the object, of any class: one that comes to an end of a transaction, whosever, or
to what is not read.  What is left is a library's own code that calls the files' back
(``outside_calls_back_only_handed``), a callback of ``weakref`` among it.

A callee that yields runs on after its call.  A context manager (``with self.transaction():``) ends the transaction
where the ``with`` is left -- at the end of its body or by a jump out of it --, so what runs inside the ``with`` is
before the end, what follows it behind (:attr:`ThroughEnd.leaves`); one that ends it before its ``yield`` does where it
stands, too.  Any other, and a context manager with no ``with`` around its call, may end it at any statement.

A call made **on** a connection or a cursor (R1881) runs the method of the files' wrapper of it
(``self.cur.initialize()`` commits), or the driver's own.  By the DB-API (PEP 249) a transaction ends by the
connection's commit, its rollback or its close, and in every driver the corpus names by leaving a ``with`` on the
connection, which commits; the methods of :data:`_KEEPS` end none, nor does a driver's function handed a cursor
(``execute_batch``); of any other nothing is read.  And a statement whose text is not of a listed kind may end it
(:func:`panda.transactions.text_ends`).

What is read goes to each function's transactions record (``through``), to the moves rule, which lays each into its own
parse of the function (:func:`panda.moves.lay_through`), and onto the build's trees for the readings that ask what a
rollback undoes (:meth:`HiddenEnds.mark`, :func:`panda.transactions.rolled_back_raises`).
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Literal, Optional, Union

from bamboo.codemap.core import callfacts, pathcond
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.flowview import _own_nodes
from bamboo.codemap.core.forward import _taking
from bamboo.codemap.core.keys import DefKey, Span, from_json
from bamboo.codemap.core.models import EndWay, ThroughEnd
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import transactions
from bamboo.codemap.panda.closing import DATABASE

_Ends = Literal["commit", "rollback"]
COMMIT: _Ends = "commit"
ROLLBACK: _Ends = "rollback"
_Def = Union[ast.FunctionDef, ast.AsyncFunctionDef]
#: The truth each parameter is known to have, by its name.
Known = frozenset[tuple[str, bool]]
_NOTHING: Known = frozenset()
#: How a run may end the transaction, and the calls down to it.
_Way = tuple[_Ends, tuple[str, ...]]
#: The shortest way of each kind that is open, a commit first; none: the run ends nothing.
_Ways = tuple[_Way, ...]
#: The names the object that holds the transaction, its connection and its cursor go by.
_HOLDERS = frozenset({"self", "conn", "cur"})
#: The methods of a connection and a cursor that end no transaction (PEP 249, and the drivers' own beside it).
_KEEPS = frozenset({"begin", "cursor", "ping", "set_session", "execute", "executemany", "fetchone", "fetchmany",
                    "fetchall", "next", "var", "getvalue", "prepare", "setinputsizes", "setoutputsize"})  # fmt: skip
#: The drivers the corpus names: a function of theirs, handed a cursor, runs statements on it and no more.
_DRIVERS = frozenset({"oracledb", "cx_Oracle", "psycopg2", "MySQLdb"})
#: The methods a run over the items of an object comes to.
_ITERATES = ("__iter__", "__next__")
#: The builtins that run one method of what they are handed.
_RUNS_ONE = {"iter": "__iter__", "next": "__next__"}
#: The kinds of site that run a method with no call written, and its names; a property's is the attribute's.
_UNWRITTEN = {
    "enter": ("__enter__", "__aenter__"), "exit": ("__exit__", "__aexit__"),
    "getattr": ("__getattribute__", "__getattr__"), "setattr": ("__setattr__",),
}  # fmt: skip
#: The special methods that run where the source shows it: those, and what a call of the class or the object runs.
_SHOWN = frozenset({"__init__", "__new__", "__call__", *(name for names in _UNWRITTEN.values() for name in names)})
#: Those of any class that may end a transaction of another object: a finalizer's, and what a descriptor is handed.
_OF_ANY = frozenset({"__del__", "__get__", "__set__", "__delete__"})
#: How a way says that the object went where nothing is read.
_HANDED = "handed to "


class HiddenEnds:
    """The reading over one build's call record; *below*: the classes at or below one; *texts*: by the place of a call
    that runs a statement (line, col, end line, end col, in its module), the words by which a text of it may end the
    transaction (:func:`panda.transactions.text_ends`)."""

    def __init__(self, sites: Sites, below: Callable[[DefKey], Iterable[DefKey]],
                 texts: Mapping[Span, str]) -> None:  # fmt: skip
        assert sites.index is not None
        self._texts = texts
        self.sites, self.index = sites, sites.index
        self._below = below
        self._families: dict[DefKey, frozenset[DefKey]] = {}
        self._nodes: dict[DefKey, _Def] = {}
        self._class_of: dict[DefKey, DefKey] = {}
        self._named: dict[str, list[DefKey]] = defaultdict(list)
        #: every def of the corpus; and each def inside a method, by the method and the name
        self._functions: dict[DefKey, _Def] = {}
        self._inner: dict[DefKey, dict[str, list[DefKey]]] = defaultdict(lambda: defaultdict(list))
        self._method_of: dict[DefKey, DefKey] = {}
        self._class_names: set[str] = set()
        for tree in self.index.trees.values():
            if tree.body and getattr(tree.body[0], "parent", None) is None:
                pathcond.attach_parents(tree)
            for one in ast.walk(tree):
                record = self.index.record_of(one)
                if record is not None and isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._functions[record.key] = one
                if record is not None and isinstance(one, ast.ClassDef):
                    self._class_names.add(one.name)
                    self._read_class(one, record.key)
        self._kept: dict[tuple[DefKey, Known], _Ways] = {}
        self._at: dict[DefKey, list[tuple[ast.expr, ThroughEnd]]] = {}
        self._own: dict[DefKey, list[tuple[ast.expr, Optional[CallSite]]]] = {}
        self._other_names: dict[DefKey, frozenset[str]] = {}
        self._without_call: dict[DefKey, list[tuple[ast.expr, CallSite]]] = {}
        #: the classes whose object may end a transaction by a commit or a rollback of its own
        ending = {self._class_of[one] for one, node in self._nodes.items() if any(transactions._ends_of(node)[1:])}
        self._bearing = frozenset(two for one in ending for two in self._family(one))
        #: the special methods Python may run anywhere
        self._unshown = [one for name, defs in sorted(self._named.items()) if re.fullmatch("__.+__", name)
                         and name not in _SHOWN for one in defs]  # fmt: skip
        self._reaching: dict[DefKey, bool] = {}
        #: every def by the name a call of it says: a constructor's by its class's
        self._called: dict[str, list[DefKey]] = defaultdict(list)
        for key, node in self._functions.items():
            built = node.name == "__init__" and key in self._class_of
            self._called[self._class_of[key].qualname.rpartition(".")[2] if built else node.name].append(key)

    def _read_class(self, cls: ast.ClassDef, key: DefKey) -> None:
        for node in [one for one in cls.body if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            method = self.index.record_of(node)
            for one in ast.walk(node) if method is not None else ():
                record = self.index.record_of(one) if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
                if record is None or method is None or not isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                self._nodes[record.key], self._class_of[record.key] = one, key
                if one is node:
                    self._named[node.name].append(record.key)
                else:
                    self._inner[method.key][one.name].append(record.key)
                    self._method_of[record.key] = method.key

    def of(self, def_: DefKey) -> tuple[ThroughEnd, ...]:
        """The calls of *def_* that may end its transaction, by line, those of one line together; none for a def of no
        class."""
        found: dict[tuple[int, bool], list[_Way]] = defaultdict(list)
        for _call, one in self.at(def_):
            found[one.line, one.leaves] += [(two.kind, two.way) for two in one.ends]
        return tuple(_end(line, ways, leaves) for (line, leaves), ways in sorted(found.items()))

    def at(self, def_: DefKey) -> list[tuple[ast.expr, ThroughEnd]]:
        """The same, each with the call, or the name of the def inside."""
        if def_ not in self._at:
            found: dict[tuple[int, bool], tuple[ast.expr, list[_Way]]] = {}
            for one, leaves, ways in self._steps(def_, {}, ()) if def_ in self._nodes else ():
                found.setdefault((id(one), leaves), (one, []))[1].extend(ways)
            if def_ in self._nodes and (ways := self._anywhere(def_)) and (first := self._first(def_)) is not None:
                found.setdefault((id(first), True), (first, []))[1].extend(ways)
            self._at[def_] = [
                (one, _end((transactions._statement_of(one) or one).lineno, ways, leaves))
                for (_id, leaves), (one, ways) in found.items()]  # fmt: skip
        return self._at[def_]

    def through(self, node: ast.AST) -> tuple[ThroughEnd, ...]:
        """:meth:`of` for the def *node*, as its transactions record holds it."""
        record = self.index.record_of(node)
        return self.of(record.key) if record is not None else ()

    def in_module(self, path: str) -> list[tuple[ast.expr, ThroughEnd]]:
        """:meth:`at` for every def of the module at *path*."""
        return [one for def_ in self._nodes if def_.module.path == path for one in self.at(def_)]

    def mark(self) -> None:
        """Mark each call of the corpus's trees that may commit (:data:`panda.transactions.MAY_COMMIT`)."""
        for def_ in self._nodes:
            for node, one in self.at(def_):
                if (one.ends[0].kind == COMMIT
                        and getattr(node, transactions.MAY_COMMIT, None) != transactions.WHERE_LEFT):  # fmt: skip
                    setattr(node, transactions.MAY_COMMIT, transactions.WHERE_LEFT if one.leaves else True)

    def _steps(self, def_: DefKey, truths: Mapping[str, bool], under_way: tuple[tuple[DefKey, Known], ...]
               ) -> Iterator[tuple[ast.expr, bool, _Ways]]:  # fmt: skip
        """Each expression of *def_*'s own code, its lambdas' with it, below which the transaction may end: whether
        where the ``with`` around it is left, and the calls down, by each kind.  Not its own ends, which the record
        names."""
        node = self._nodes[def_]
        for one, site in self._own_code(def_):
            if not _open(node, one, truths):
                continue
            yield from self._on_a_holder(def_, one, under_way)
            if not isinstance(one, ast.Call):
                named = self._inside(def_, one.id) if isinstance(one, ast.Name) else self._methods(def_, one)
                for two in named:
                    if ways := self._ways(two, _NOTHING, under_way):
                        yield one, self._yields(two), ways
                continue
            if transactions.ends_by_name(one):  # a lambda's
                yield one, False, ((ROLLBACK if transactions.rolls_back(one) else COMMIT, (_said(def_, one),)),)
                continue
            if site is not None and (said := self._texts.get(site.site.span)):
                yield one, False, _either(said)
            context = isinstance(getattr(one, "parent", None), ast.withitem)
            callees = self._callees(def_, one, site)
            for callee in callees:
                told = self._told(one, callee, truths)
                if ways := self._ways(callee, told, under_way):
                    yield one, self._yields(callee), ways
                    if context and self._ends_first(callee, told, under_way):
                        yield one, False, ways
            for given in self._handing(def_, one):
                if ways := self._into(def_, one, given, site, callees, under_way):
                    yield from ((one, leaves, ways) for leaves in ((False, True) if context else (False,)))
        for one, site in self._unwritten(def_):
            if _open(node, one, truths):
                for callee in self._run_by(def_, site):
                    if ways := self._ways(callee, _NOTHING, under_way):
                        yield one, site.site.kind == "exit", ways

    def _unwritten(self, def_: DefKey) -> list[tuple[ast.expr, CallSite]]:
        """The sites of *def_* that run a method with no call written, each at the expression it stands at."""
        if def_ not in self._without_call:
            held = {(one.lineno, one.col_offset, one.end_lineno, one.end_col_offset): one
                    for one in ast.walk(self._nodes[def_]) if isinstance(one, ast.expr)}  # fmt: skip
            self._without_call[def_] = [
                (held[one.site.span.line, one.site.span.col, one.site.span.end_line, one.site.span.end_col], one)
                for one in self.sites.calls_from(def_) if one.site.kind in _UNWRITTEN]  # fmt: skip
        return self._without_call[def_]

    def _run_by(self, def_: DefKey, site: CallSite) -> list[DefKey]:
        """The methods on the object of *def_* that *site*, which writes no call, may run."""
        found = [target.def_ for one in site.outcomes for target in one.targets]
        if not site.outcomes or any(one.open is not None for one in site.outcomes):
            found += [one for name in _UNWRITTEN[site.site.kind] for one in self._named.get(name, ())]
            read = (site.callee or {}).get("attr")
            found += [one for one in self._named.get(str(read), ()) if self._nodes[one].decorator_list]
        return [one for one in dict.fromkeys(found) if one in self._nodes and self._one_object(def_, one)]

    def _anywhere(self, def_: DefKey) -> _Ways:
        """How a special method that Python runs where nothing in the source says so may end the transaction of the
        object of *def_*."""
        if not self._family(self._class_of[def_]) & self._bearing:
            return ()
        found: list[_Way] = []
        for one in self._unshown:
            name, wrapper = self._nodes[one].name, self._class_of[one].qualname in callfacts.DRIVER_CLASSES
            if name in _OF_ANY and self._comes_to_an_end(one):
                found += _either(f"{one.qualname}, at any time")
            elif self._one_object(def_, one) or (wrapper and name not in _ITERATES):  # whose loops stand where they are
                found += self._ways(one, _NOTHING, ())
        return _shortest(found)

    def _comes_to_an_end(self, start: DefKey) -> bool:
        """Whether *start*, or a def below it of any class, commits, rolls back or comes to the database; a call left
        open runs every def of its name, and one of no name may run anything."""
        if start not in self._reaching:
            met: set[DefKey] = set()
            todo, ends = [start], False
            while todo and not ends:
                here = todo.pop()
                if here in met:
                    continue
                met.add(here)
                node = self._functions.get(here)
                ends = node is None or any(
                    transactions.ends_by_name(one) for one in ast.walk(node) if isinstance(one, ast.Call))  # fmt: skip
                for site in self.sites.calls_from(here):
                    todo += [target.def_ for one in site.outcomes for target in one.targets]
                    ends = ends or any(one.closed is not None and one.closed.name in DATABASE for one in site.outcomes)
                    if not site.outcomes or any(one.open is not None for one in site.outcomes):
                        named = (site.callee or {}).get("attr") if site.site.kind == "call" else None
                        ends = ends or named is None
                        todo += self._called.get(str(named), ())
            self._reaching[start] = ends
        return self._reaching[start]

    def _first(self, def_: DefKey) -> Optional[ast.expr]:
        """The first expression of the body of *def_* that is no ``with``'s: what an end at any statement is said at."""
        node = self._nodes[def_]
        held = [one for one in _own_nodes(node) if isinstance(one, ast.expr)
                and (statement := transactions._statement_of(one)) is not None and statement is not node
                and not isinstance(statement, (ast.With, ast.AsyncWith))]  # fmt: skip
        return min(held, key=lambda one: (one.lineno, one.col_offset), default=None)

    def _on_a_holder(self, def_: DefKey, one: ast.expr, under_way: tuple[tuple[DefKey, Known], ...]
                     ) -> Iterator[tuple[ast.expr, bool, _Ways]]:  # fmt: skip
        """The ways *one* ends the transaction as a use of a connection or a cursor: a call made on it, a ``with``, or a
        run over its items."""
        up = getattr(one, "parent", None)
        methods: list[str] = []
        if isinstance(one, ast.Call) and isinstance(one.func, ast.Attribute) and self._wrapped(def_, one.func.value):
            name = one.func.attr
            methods = [name]
            if name not in _KEEPS and not self._of_a_wrapper(name) and not transactions.ends_by_name(one):
                yield one, False, _either(f"{ast.unparse(one.func)}, not read")
        elif isinstance(up, ast.withitem) and up.context_expr is one and self._wrapped(def_, one):
            if getattr(one, "attr", getattr(one, "id", "")) not in callfacts.CURSOR_NAMES:
                yield one, True, _either(f"with {ast.unparse(one)}")
        elif _iterated(one) and self._wrapped(def_, one):
            methods = [*_ITERATES]
        for name in methods:
            for callee in self._of_a_wrapper(name):
                if ways := self._ways(callee, _NOTHING, under_way):
                    yield one, False, ways

    def _wrapped(self, def_: DefKey, value: ast.expr) -> bool:
        """Whether *value* is a connection or a cursor of the object of *def_*, by its name."""
        return self._class_of[def_] in self._bearing and not transactions._is_self(value) and isinstance(
            value, (ast.Name, ast.Attribute)) and self._holds(def_, value)  # fmt: skip

    def _of_a_wrapper(self, name: str) -> list[DefKey]:
        """The methods *name* of the files' wrappers of a connection or a cursor."""
        return [one for one in self._named.get(name, ())
                if self._class_of[one].qualname in callfacts.DRIVER_CLASSES]  # fmt: skip

    def _own_code(self, def_: DefKey) -> list[tuple[ast.expr, Optional[CallSite]]]:
        """The calls *def_* makes itself or in a lambda, each with its record, less its own ends; where it reads as a
        value a def inside it or a method of its object; and a connection or a cursor in a ``with`` or run over."""
        if def_ not in self._own:
            placed = {(one.site.span.line, one.site.span.col, one.site.span.end_line, one.site.span.end_col): one
                      for one in self.sites.calls_from(def_) if one.site.kind == "call"}  # fmt: skip
            found: list[tuple[ast.expr, Optional[CallSite]]] = []
            scopes: list[ast.AST] = [self._nodes[def_]]
            while scopes:
                scope = scopes.pop()
                for node in _own_nodes(scope):
                    if isinstance(node, ast.Lambda):
                        scopes.append(ast.Expression(node.body))
                    elif isinstance(node, ast.Call) and not (
                            transactions.ends_by_name(node) and not isinstance(scope, ast.Expression)):  # fmt: skip
                        found.append((node, placed.get((node.lineno, node.col_offset, node.end_lineno or 0,
                                                        node.end_col_offset or 0))))  # fmt: skip
                    elif (isinstance(node, ast.Name) and self._inside(def_, node.id)) or (
                            isinstance(node, ast.Attribute) and self._methods(def_, node)):  # fmt: skip
                        up = getattr(node, "parent", None)
                        if not (isinstance(up, ast.Call) and up.func is node):
                            found.append((node, None))
                    elif isinstance(node, (ast.Name, ast.Attribute)) and (
                            isinstance(getattr(node, "parent", None), ast.withitem) or _iterated(node)):  # fmt: skip
                        found.append((node, None))
            self._own[def_] = sorted(found, key=lambda one: (one[0].lineno, one[0].col_offset, _said(def_, one[0])))
        return self._own[def_]

    def _inside(self, def_: DefKey, name: str) -> list[DefKey]:
        """The defs *name* inside the method *def_* is, or is inside of."""
        return self._inner[self._method_of.get(def_, def_)].get(name, [])

    def _methods(self, def_: DefKey, read: ast.expr) -> list[DefKey]:
        """The methods the attribute *read* may be, of the object of *def_*."""
        named = self._named.get(read.attr, ()) if isinstance(read, ast.Attribute) else ()
        return [one for one in named if self._one_object(def_, one)]

    def _callees(self, def_: DefKey, call: ast.Call, site: Optional[CallSite]) -> list[DefKey]:
        """The defs *call* may run on the object of *def_*: where the record places it; by its name where the record
        leaves it open, closes it at the database, or has it not."""
        named = call.func.attr if isinstance(call.func, ast.Attribute) else ""
        outcomes = site.outcomes if site is not None else ()
        by_name = not outcomes or any(
            one.open is not None or (one.closed is not None and one.closed.name in DATABASE) for one in outcomes)
        targets = [target.def_ for one in outcomes for target in one.targets]
        both = [*targets, *(self._named.get(named, ()) if by_name else ())]
        both += self._inside(def_, call.func.id) if isinstance(call.func, ast.Name) else []
        return [one for one in dict.fromkeys(both) if one in self._nodes and self._one_object(def_, one)]

    def _handing(self, def_: DefKey, call: ast.Call) -> list[ast.expr]:
        """What *call* hands on that is the object of *def_*, its connection or its cursor, or holds one; none where an
        object of the class ends no transaction."""
        if self._class_of[def_] not in self._bearing:
            return []
        return [one for one in (*call.args, *(two.value for two in call.keywords)) if self._holds(def_, one)]

    def _holds(self, def_: DefKey, value: ast.expr) -> bool:
        if isinstance(value, ast.Name):
            return value.id in _HOLDERS or value.id in self._aliases(def_)
        if isinstance(value, ast.Attribute):
            return value.attr in _HOLDERS
        if isinstance(value, ast.Call):  # what is handed it may give it back: ``get_entity_module(self)``
            return any(self._holds(def_, one) for one in (*value.args, *(two.value for two in value.keywords)))
        if isinstance(value, (ast.Subscript, ast.Compare, ast.Lambda)):
            return False  # a value of its own; a lambda is read where it stands
        return any(self._holds(def_, one) for one in ast.iter_child_nodes(value) if isinstance(one, ast.expr))

    def _aliases(self, def_: DefKey) -> frozenset[str]:
        """The names *def_* binds to a connection, a cursor or the object, beside :data:`_HOLDERS`."""
        found = self._other_names.get(def_)
        while found is None:
            held = self._other_names.setdefault(def_, frozenset())
            stores = [(target, one.value) for one in _own_nodes(self._nodes[def_])
                      if isinstance(one, (ast.Assign, ast.NamedExpr))
                      for target in (one.targets if isinstance(one, ast.Assign) else [one.target])]  # fmt: skip
            more = {one.id for target, value in stores if self._holds(def_, value) for one in ast.walk(target)
                    if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Store)} - _HOLDERS  # fmt: skip
            self._other_names[def_] = held | more
            found = held if more <= held else None
        return found

    def _into(self, def_: DefKey, call: ast.Call, given: ast.expr, site: Optional[CallSite], callees: list[DefKey],
              under_way: tuple[tuple[DefKey, Known], ...]) -> _Ways:  # fmt: skip
        """What comes of the object *call* hands on as *given*: nothing where each def it may run is read and ends none
        by it -- a method of the one object that takes it under a name of :data:`_HOLDERS`, read as a method, or a
        function that only calls methods of it --, the ways of those that do, else an end of either kind."""
        named = call.func.attr if isinstance(call.func, ast.Attribute) else ast.unparse(call.func)
        unread = _either(f"{_HANDED}{named}")
        outcomes = site.outcomes if site is not None else ()
        if self._wrapped(def_, given) and self._a_driver_s(def_, call.func):
            return ()
        if isinstance(call.func, ast.Name) and call.func.id in _RUNS_ONE and self._wrapped(def_, given):
            return _shortest(way for one in self._of_a_wrapper(_RUNS_ONE[call.func.id])
                             for way in self._ways(one, _NOTHING, under_way))  # fmt: skip
        runs = [target.def_ for one in outcomes for target in one.targets]
        if not outcomes or any(not one.targets for one in outcomes):
            on_itself = isinstance(call.func, ast.Attribute) and transactions._is_self(call.func.value)
            if not on_itself or not callees:
                return unread
            runs += callees
        ways: list[_Way] = []
        for callee in dict.fromkeys(runs):
            node = self._functions.get(callee)
            if node is None:
                return unread
            bound = callee in self._class_of and not self._on_the_class(call) and not _static(node)
            names = _taking(node, call, given, bound)
            if not names:
                return unread
            if callee in self._nodes and self._one_object(def_, callee):
                if not set(names) <= _HOLDERS:
                    return unread
                continue
            got = self._only_calls(def_, callee, names, under_way) if (
                isinstance(given, ast.Name) and given.id == "self") else None  # fmt: skip
            if got is None:
                return unread
            ways += got
        return _shortest(ways)

    def _a_driver_s(self, def_: DefKey, func: ast.expr) -> bool:
        """Whether what is called is a function of a driver's (:data:`_DRIVERS`), by the import that names it: at the
        call, or at every store of the attribute called in the object's classes (``self.alt_executemany``)."""
        if isinstance(func, ast.Name):
            return self._imported_from_a_driver(self._nodes[def_], func.id)
        if not isinstance(func, ast.Attribute) or not transactions._is_self(func.value):
            return False
        stores = [(node, one.value) for method, node in self._nodes.items() if self._one_object(def_, method)
                  for one in _own_nodes(node) if isinstance(one, ast.Assign) for target in one.targets
                  if isinstance(target, ast.Attribute) and target.attr == func.attr]  # fmt: skip
        given = [(node, value) for node, value in stores
                 if not (isinstance(value, ast.Constant) and value.value is None)]  # fmt: skip
        return bool(given) and all(isinstance(value, ast.Name) and self._imported_from_a_driver(node, value.id)
                                   for node, value in given)  # fmt: skip

    def _imported_from_a_driver(self, def_: ast.AST, name: str) -> bool:
        """Whether *def_* binds *name* by imports from a driver alone."""
        roots = {(one.module or "").split(".")[0] for one in _own_nodes(def_) if isinstance(one, ast.ImportFrom)
                 for two in one.names if (two.asname or two.name) == name}  # fmt: skip
        return bool(roots) and roots <= _DRIVERS and not _bound_again(def_, name)

    def _only_calls(self, def_: DefKey, function: DefKey, names: Iterable[str],
                    under_way: tuple[tuple[DefKey, Known], ...]) -> Optional[list[_Way]]:  # fmt: skip
        """The ways the *function* handed the object of *def_* as *names* ends its transaction, by the methods it calls
        on it; None where it does anything else with it."""
        found: list[_Way] = []
        reads = [one for one in ast.walk(self._functions[function]) if isinstance(one, ast.Name) and one.id in names]
        for read in reads:
            up = getattr(read, "parent", None)
            call = getattr(up, "parent", None)
            if not (isinstance(up, ast.Attribute) and isinstance(call, ast.Call) and call.func is up):
                return None
            methods = [one for one in self._named.get(up.attr, ()) if self._one_object(def_, one)]
            if not methods:
                return None
            for method in methods:
                found += [(kind, (_said(function, call), *steps))
                          for kind, steps in self._ways(method, self._told(call, method, {}), under_way)]  # fmt: skip
        return found

    def _on_the_class(self, call: ast.Call) -> bool:
        """Whether *call* is made on a class, which hands the object itself first (``Base.load(self, False)``)."""
        on = call.func.value if isinstance(call.func, ast.Attribute) else None
        return (on.id if isinstance(on, ast.Name) else on.attr if isinstance(on, ast.Attribute) else ""
                ) in self._class_names  # fmt: skip

    def _one_object(self, a: DefKey, b: DefKey) -> bool:
        """Whether one object may run the methods *a* and *b*: some class is at or below the class of each."""
        return bool(self._family(self._class_of[a]) & self._family(self._class_of[b]))

    def _family(self, cls: DefKey) -> frozenset[DefKey]:
        if cls not in self._families:
            self._families[cls] = frozenset({cls, *self._below(cls)})
        return self._families[cls]

    def _told(self, call: ast.Call, callee: DefKey, known: Mapping[str, bool]) -> Known:
        """What *call* tells of *callee*'s parameters (:func:`_handed`); nothing where it is made on the class."""
        return _NOTHING if self._on_the_class(call) else _handed(call, self._nodes[callee], known)

    def _ways(self, def_: DefKey, known: Known, under_way: tuple[tuple[DefKey, Known], ...]) -> _Ways:
        """How a run of *def_*, its parameters *known* so, may end the transaction: by a commit, a rollback, either or
        none, each with the calls down to it."""
        key = (def_, known)
        if key in self._kept:
            return self._kept[key]
        if key in under_way:
            return ()  # its own turn again: what it does is read where it was first met
        node, truths = self._nodes[def_], dict(known)
        _begins, commits, rollbacks = transactions._ends_of(node)
        found: list[_Way] = []
        for kind, statements in ((COMMIT, commits), (ROLLBACK, rollbacks)):
            found += [(kind, (_said(def_, one),)) for one in statements if _open(node, one, truths)]
        if len({kind for kind, _steps in found}) < 2:
            found += [(kind, (_said(def_, one), *steps)) for one, _leaves, ways in self._steps(
                def_, truths, (*under_way, key)) for kind, steps in ways]  # fmt: skip
        best = _shortest(found)
        if not under_way:
            self._kept[key] = best
        return best

    def _yields(self, def_: DefKey) -> bool:
        return any(isinstance(one, (ast.Yield, ast.YieldFrom)) for one in _own_nodes(self._nodes[def_]))

    def _ends_first(self, def_: DefKey, known: Known, under_way: tuple[tuple[DefKey, Known], ...]) -> bool:
        """Whether *def_*, which yields, may end the transaction on a line before its last ``yield``."""
        node = self._nodes[def_]
        last = max((one.lineno for one in _own_nodes(node) if isinstance(one, (ast.Yield, ast.YieldFrom))), default=0)
        _begins, commits, rollbacks = transactions._ends_of(node)
        ends: list[Union[ast.stmt, ast.expr]] = [*commits, *rollbacks]
        ends += [one for one, _leaves, _ways in self._steps(def_, dict(known), under_way)]
        return any(one.lineno < last for one in ends)


def _iterated(one: ast.expr) -> bool:
    """Whether Python runs over the items of *one* where it stands, no call written: a loop, a comprehension, ``*one``,
    ``yield from``, an unpacking, ``in``."""
    up = getattr(one, "parent", None)
    if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)):
        return up.iter is one
    if isinstance(up, ast.Assign):
        return up.value is one and any(isinstance(target, (ast.Tuple, ast.List)) for target in up.targets)
    if isinstance(up, ast.Compare):
        return any(held is one and isinstance(op, (ast.In, ast.NotIn))
                   for op, held in zip(up.ops, up.comparators, strict=True))  # fmt: skip
    return isinstance(up, (ast.Starred, ast.YieldFrom))


def _shortest(ways: Iterable[_Way]) -> _Ways:
    """The way of each kind, a commit first: one that is read before one nothing is read of, then the shortest."""
    held: dict[_Ends, list[tuple[str, ...]]] = {COMMIT: [], ROLLBACK: []}
    for kind, steps in ways:
        held[kind].append(steps)
    return tuple((kind, min(found, key=lambda one: (one[-1].startswith(_HANDED), len(one), one)))
                 for kind, found in held.items() if found)  # fmt: skip


def _either(said: str) -> _Ways:
    """What is not read may commit or roll back."""
    return (COMMIT, (said,)), (ROLLBACK, (said,))


def _end(line: int, ways: Iterable[_Way], leaves: bool) -> ThroughEnd:
    return ThroughEnd(line=line, leaves=leaves,
                      ends=tuple(EndWay(kind=kind, way=steps) for kind, steps in _shortest(ways)))  # fmt: skip


def _said(def_: DefKey, node: Union[ast.stmt, ast.expr]) -> str:
    return f"{def_.qualname.rsplit('.', 1)[-1]}:{node.lineno}"


def _handed(call: ast.Call, callee: _Def, known: Mapping[str, bool]) -> Known:
    """What *call* tells of the truth of *callee*'s parameters: a constant handed, or the default's; one of the caller's
    own that is *known*.  Not one the callee binds again, nor any after a spread."""
    args = callee.args
    plain = [*args.posonlyargs, *args.args]
    given: dict[str, ast.expr] = {}
    for one, value in [*zip(plain[len(plain) - len(args.defaults) :], args.defaults, strict=True),
                       *zip(args.kwonlyargs, args.kw_defaults, strict=True)]:  # fmt: skip
        if value is not None:
            given[one.arg] = value
    spread = any(isinstance(one, ast.Starred) for one in call.args) or any(one.arg is None for one in call.keywords)
    if spread:
        given = {}
    here = {one.arg: value for one, value in zip(plain[0 if _static(callee) else 1 :], call.args, strict=False)
            } | {one.arg: one.value for one in call.keywords if one.arg is not None}  # fmt: skip
    found = {}
    for name, value in (given | ({} if spread else here)).items():
        truth = _truth(value, known if name in here else {})
        if truth is not None and not _bound_again(callee, name):
            found[name] = truth
    return frozenset(found.items())


def _static(def_: _Def) -> bool:
    return any(ast.unparse(one) == "staticmethod" for one in def_.decorator_list)


def _bound_again(def_: ast.AST, name: str) -> bool:
    return any(isinstance(one, ast.Name) and one.id == name and isinstance(one.ctx, (ast.Store, ast.Del))
               for one in ast.walk(def_))  # fmt: skip


def _truth(test: ast.expr, known: Mapping[str, bool]) -> Optional[bool]:
    """The truth of *test* where the names of *known* have theirs; None where that does not tell it."""
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, ast.Name):
        return known.get(test.id)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        held = _truth(test.operand, known)
        return None if held is None else not held
    if isinstance(test, ast.BoolOp):
        parts = [_truth(one, known) for one in test.values]
        decides = isinstance(test.op, ast.Or)
        return decides if decides in parts else None if None in parts else not decides
    return None


def _open(def_: _Def, node: ast.AST, known: Mapping[str, bool]) -> bool:
    """Whether a run of *def_* may come to *node*: no ``if`` around it is shut by what is *known*."""
    below: Any = node
    up: Any = getattr(node, "parent", None)
    while up is not None and up is not def_:
        if isinstance(up, ast.If):
            held = _truth(up.test, known)
            if (held is False and any(one is below for one in up.body)) or (
                    held is True and any(one is below for one in up.orelse)):  # fmt: skip
                return False
        below, up = up, getattr(up, "parent", None)
    return True


def texts_that_end(statements: Iterable[Mapping[str, Any]], runs: Iterable[Mapping[str, Any]]) -> dict[Span, str]:
    """By the place of each call that runs a statement of *statements* whose text may end the transaction, its words
    (:func:`panda.transactions.text_ends`); a run of statements stored elsewhere (*runs*, ``runs_deferred`` and
    ``runs_queued``, by topic) may run any of these.  A run with a text not read is none here: the build refuses it but
    where every text of it starts with SELECT (``sqlqueue.refuse_unread_runs``)."""
    def place(site: Any) -> Span:
        found = from_json(site["span"], "Span")
        assert isinstance(found, Span)
        return found

    found: dict[Span, str] = {}
    for one in statements:
        if said := transactions.text_ends(str(one["text"])):
            found.setdefault(place(one["key"]["site"]), said)
    any_of = min(found.values(), default="")
    for run in runs:
        if any_of and (run.get("runs_deferred") or run.get("runs_queued")):
            found.setdefault(place(run["site"]), f"{any_of}, stored")
    return found
