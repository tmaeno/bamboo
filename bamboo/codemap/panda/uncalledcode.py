"""The census uncalled-code: what the code that runs where no call is written reaches (R2070, R2071; design V58 d2).

A reader who says which pass wrote a row reads the statements that the pass's call records hold.  Python runs some code
where no call is written -- a property at a load, ``__getitem__`` at a subscript, ``__del__`` and a signal's handler
at any statement, what a context manager has below its ``yield`` at the end of the block -- and no record of a call
says so there.  Did one of them write a task's row, the row would be laid to another pass, and nothing would show it.
So a build asks its own pin.

**Asked of** (:data:`ASKED`): every special method but ``__init__`` and ``__call__``, every property's def, every
generator and generator expression, every handler -- a function that a library call keeps to run later
(``stdlib_facts.KEPT_TO_RUN``: a signal's, an exit's, ``map``'s) --, the ``__init__`` that an object of a class over a
builtin exception is made by (pickle and copy make one) and every module's body, its classes' among it, but what
stands under ``if __name__ == "__main__":``.  ``__call__`` runs by a written call, or where the object is handed over:
both have a site.  A coroutine's body runs at an ``await``, which is written.  A class with a base that neither the
corpus nor Python's builtins define may be an exception too: it is counted with that base, and its ``__init__`` is not
followed (the boundary ``unknown-bases``).

**Read** is every def that such code reaches, by every target of every call record, and what those write: an INSERT, an
UPDATE, a DELETE, a MERGE, by its table, and a run whose texts are not every one.

**An open call** on the way, or a handler that is not read, may land elsewhere, and is closed by a rule or not at all:

- *by name*: ``x.N(..)`` on a receiver of no known class lands at a corpus def of the name ``N``, or outside.  Every
  such def is read too, and the ``__init__`` of a class so named.  Not where the corpus stores an attribute ``N``
  anywhere, which may hold any callable, nor where ``N`` runs a statement it is handed (``sql.runners_over``);
- *by use*: an attribute, an operator, a ``with``, a comparison, or a builtin on such a value runs special methods and
  properties, which are all asked themselves;
- any other breaks the premise, but one met from a module's body alone: a decorator that is a call's value, a class
  looked up in a dict.  Those are counted, and the boundary ``module-bodies`` says so.

The premise holds where no such code reaches a write of a followed table (:func:`followed_tables`), of a table not read,
or a run not read whole.  A write of another table is a hit that breaks nothing.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional, Union

from bamboo.codemap.core import census as C
from bamboo.codemap.core import stdlib_facts
from bamboo.codemap.core.bases import ClassBases
from bamboo.codemap.core.callsites import CallSite
from bamboo.codemap.core.corpus import base_name, span_of
from bamboo.codemap.core.flowview import FlowView
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    Scope,
    Span,
    from_json,
)
from bamboo.codemap.core.view import Sites
from bamboo.codemap.panda import sql

SPECIAL, PROPERTY, GENERATOR, HANDLER, EXCEPTION_INIT, BODY = (
    "special-method", "property", "generator", "handler", "exception-init", "module-body")  # fmt: skip
#: The code asked of, as the form of a hit.
ASKED = (SPECIAL, PROPERTY, GENERATOR, HANDLER, EXCEPTION_INIT, BODY)
BY_NAME, BY_USE, OPEN, IN_A_BODY = "open-by-name", "open-by-use", "open-call", "open-in-a-body"
UNKNOWN_BASE = "init-unknown-base"
FORMS = (*ASKED, BY_NAME, BY_USE, OPEN, IN_A_BODY, UNKNOWN_BASE)
#: A write's table that the text does not name.
NOT_READ = "?"

#: The one way a call is open that a name closes: its receiver's class is not known.
_NO_CLASS = "receiver-undeclared"
_WRITTEN_CALLS = ("call", "decorate", "handed")
#: What the code asked of is: a def, a module, or a generator expression, by its span.
Start = Union[DefKey, Module, Span]
_PROPERTY = ("property", "cached_property", *sorted(stdlib_facts.PROPERTY_ACCESSORS))


@dataclass(frozen=True, order=True)
class Hit:
    """Code asked of that reaches a write (*tables*, :data:`NOT_READ` for one not read) or a run not read whole
    (*unread*), at its def (*def_*: the one around a generator expression, "" for a module's body); an open call on the
    way, by how it is closed; or a class (*def_*) with a *base* that is not known, "?" for one that may be any."""

    module: str
    line: int
    form: str
    def_: str = ""
    tables: tuple[str, ...] = ()
    unread: bool = False
    base: str = ""


@dataclass
class _Direct:
    """What a scope's own code does: the *tables* it writes, a run not read whole, the defs its calls land at, and its
    open calls, each with its closing."""

    tables: set[str]
    unread: bool
    lands: list[DefKey]
    opens: list[tuple[CallSite, str]]


class UncalledCode:
    """The reading over one build's or one dump's *sites*, *statements* and *runs* (their JSON)."""

    def __init__(self, sites: Sites, statements: Iterable[Mapping[str, Any]],
                 runs: Iterable[Mapping[str, Any]]) -> None:  # fmt: skip
        assert sites.index is not None
        self.sites, self.index, self.flow = sites, sites.index, FlowView(sites.index)
        self._bases = ClassBases(sites.index)
        self._found: dict[Module, list[CallSite]] = defaultdict(list)
        for site in sites.found:
            self._found[site.site.span.module].append(site)
        scope_of = {one.site.span: one.scope for one in sites.found}
        # what the runs of a scope write, each with its place; None for a run not read whole
        self._written: dict[Union[Scope, Module], list[tuple[Span, Optional[str]]]] = defaultdict(list)
        for one in statements:
            if one["op"] != "select":
                named = [str(use["table"]["name"]).lower() for use in one["tables"]]
                self._writes(one["key"]["site"], named[0] if named else NOT_READ, scope_of)
        for run in runs:
            if not run["complete"]:
                self._writes(run["site"], None, scope_of)
        self._bodies: dict[Module, list[Scope]] = defaultdict(list)
        for scope in sites.scopes():
            if isinstance(scope, (ModuleBody, ClassBody)):
                self._bodies[scope.module if isinstance(scope, ModuleBody) else scope.cls.module].append(scope)
        self._named, self._classes = self._names()
        self._stored = set(_stored_names(self.index.trees.values()))
        self._runners = frozenset(sql.runners_over(self.index.trees.values()))
        self._read: dict[Union[Scope, Span], _Direct] = {}
        self._handled, self._unhandled = self._handlers()

    def _writes(self, site: Any, table: Optional[str], scope_of: Mapping[Span, Scope]) -> None:
        span = from_json(site["span"], "Span")
        assert isinstance(span, Span)
        around = self.flow.function_of(self.flow.statement_of(span))
        for at in (scope_of.get(span) or around or ModuleBody(span.module), span.module):
            self._written[at].append((span, table))

    def _names(self) -> tuple[dict[str, list[DefKey]], dict[str, list[DefKey]]]:
        """The corpus's defs and its classes, each by its last name."""
        named: dict[str, list[DefKey]] = defaultdict(list)
        classes: dict[str, list[DefKey]] = defaultdict(list)
        for key, record in self.index.records.items():
            (classes if record.kind == "class" else named)[key.qualname.rsplit(".", 1)[-1]].append(key)
        return named, classes

    # --- what is asked ----------------------------------------------------------------------------------------------

    def asked(self) -> Iterator[tuple[str, Start]]:
        classes = []
        for key, record in self.index.records.items():
            form = self._form(key) if record.kind == "function" else None
            if form is not None:
                yield form, key
            classes += [key] if record.kind == "class" else []
        for module, tree in self.index.trees.items():
            laid = (one for one in ast.walk(tree) if isinstance(one, ast.GeneratorExp))
            yield from ((GENERATOR, span_of(module, one)) for one in laid)
        yield from ((HANDLER, one) for one in self._handled)
        made = {one for key in classes if any(map(_is_exception, self._bases.outside_above(key)[0]))
                for one in self._inits(key)}  # fmt: skip
        yield from ((EXCEPTION_INIT, one) for one in made)
        yield from ((BODY, module) for module in self.index.trees)

    def _form(self, key: DefKey) -> Optional[str]:
        node, (above, _dot, name) = self.flow.node_of(key), key.qualname.rpartition(".")
        held = self.index.records.get(DefKey(key.module, above, 0)) if above else None
        decorators = getattr(node, "decorator_list", ())
        if any(base_name(one) in _PROPERTY for one in decorators):
            return PROPERTY
        if any(self._bases.outside(key.module, one) & stdlib_facts.KEPT_TO_RUN.keys() for one in decorators):
            return HANDLER
        if held is not None and held.kind == "class" and _special(name) and name not in ("__init__", "__call__"):
            return SPECIAL
        return GENERATOR if any(isinstance(one, (ast.Yield, ast.YieldFrom)) and self.flow._enclosing_scope(one) is node
                                for one in ast.walk(node)) else None  # fmt: skip

    def _unknown(self) -> Iterator[Hit]:
        """The classes with an ``__init__`` in the corpus and a base that neither the corpus nor the builtins define."""
        for key, record in self.index.records.items():
            if record.kind == "class" and self._inits(key):
                outside, unread = self._bases.outside_above(key)
                for base in (*(one for one in outside if not one.startswith("builtins.")), *([NOT_READ] * unread)):
                    line = getattr(self.flow.node_of(key), "lineno", 0)
                    yield Hit(key.module.path, line, UNKNOWN_BASE, key.qualname, base=base)

    def _handlers(self) -> tuple[set[DefKey], list[tuple[Span, str]]]:
        """The defs that a library call keeps to run later, and where one is handed or stored that its record does not
        name, by how that is closed."""
        found, opens = set(), []
        for module, tree in self.index.trees.items():
            handed = {one.site.span: one for one in self._found[module] if one.site.kind == "handed"}
            for node in ast.walk(tree):
                for value in self._kept(module, node):
                    closing, lands = self._function(module, value, handed)
                    found |= set(lands)
                    opens += [(span_of(module, value), closing)] if closing else []
        return found, opens

    def _kept(self, module: Module, node: ast.AST) -> list[ast.expr]:
        """What *node*, a call or a store, has the library keep to run later."""
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            stored = any(isinstance(two, ast.Attribute) and self._bases.outside(module, two) & stdlib_facts.HOOKS
                         for one in targets for two in ast.walk(one))  # fmt: skip
            return [node.value] if stored and node.value is not None else []
        if not isinstance(node, ast.Call):
            return []
        names, found = {*self._bases.outside(module, node.func), getattr(node.func, "attr", "")}, []
        for name in names & stdlib_facts.KEPT_TO_RUN.keys():
            places, keywords = stdlib_facts.KEPT_TO_RUN[name]
            if name != "builtins.iter" or len(node.args) > 1:
                given = node.args[: max(places, default=-1) + 1]
                found += [one for at, one in enumerate(given) if at in places or isinstance(one, ast.Starred)]
                found += [one.value for one in node.keywords if keywords and one.arg in (*keywords, None)]
        return found

    def _function(self, module: Module, value: ast.expr, handed: Mapping[Span, CallSite]) -> tuple[str, list[DefKey]]:
        """The defs that the function *value* may be, and how it is closed where no record says; "" where one does, or
        where it is of the library."""
        site = handed.get(span_of(module, value))
        if site is not None:
            closing = OPEN if any(one.open for one in site.outcomes) else ""
            return closing, [target.def_ for one in site.outcomes for target in one.targets]
        if isinstance(value, ast.Constant) or self._bases.only_outside(module, value):
            return "", []
        if isinstance(value, ast.Call) and "functools.partial" in self._bases.outside(module, value.func):
            return self._function(module, value.args[0], handed) if value.args else (OPEN, [])
        return self._by_name({value.attr}) if isinstance(value, ast.Attribute) else (OPEN, [])

    # --- what it reaches --------------------------------------------------------------------------------------------

    def hits(self) -> tuple[Hit, ...]:
        found: set[Hit] = set(self._unknown())
        opens: dict[tuple[str, int], set[str]] = defaultdict(set)
        for span, closing in self._unhandled:
            opens[span.module.path, span.line].add(closing)
        for form, start in self.asked():
            tables, unread, met = self._below(start)
            if tables or unread:
                found.add(Hit(*self._place(start, form), tuple(sorted(tables)), unread))
            for site, closing in met:
                at = (site.site.span.module.path, site.site.span.line)
                opens[at].add(IN_A_BODY if closing == OPEN and form == BODY else closing)
        for (path, line), closings in opens.items():
            found |= {Hit(path, line, one) for one in closings if not (one == IN_A_BODY and OPEN in closings)}
        return tuple(sorted(found))

    def _place(self, start: Start, form: str) -> tuple[str, int, str, str]:
        if isinstance(start, Module):
            return start.path, 1, form, ""
        if isinstance(start, Span):
            around = self.flow.function_of(self.flow.statement_of(start))
            return start.module.path, start.line, form, around.qualname if around is not None else ""
        return start.module.path, getattr(self.flow.node_of(start), "lineno", 0), form, start.qualname

    def _below(self, start: Start) -> tuple[set[str], bool, list[tuple[CallSite, str]]]:
        """The tables that the code at *start* and every def it reaches write, whether a run of them is not read whole,
        and the open calls on the way."""
        met: set[Union[Scope, Span]] = set()
        todo: list[Union[Scope, Span]] = list(self._bodies[start]) if isinstance(start, Module) else [start]
        tables, unread, opens = set(), False, []
        while todo:
            scope = todo.pop()
            if scope in met:
                continue
            met.add(scope)
            direct = self._direct(scope)
            tables |= direct.tables
            unread = unread or direct.unread
            opens += direct.opens
            todo += direct.lands
        return tables, unread, opens

    def _direct(self, at: Union[Scope, Span]) -> _Direct:
        """What the code of the scope or in the span *at* does itself."""
        if at not in self._read:
            if isinstance(at, Span):
                sites = [one for one in self._found[at.module] if _within(one.site.span, at)]
                written = [table for span, table in self._written.get(at.module, ()) if _within(span, at)]
            else:
                arms = _main_arms(self.index.trees[at.module]) if isinstance(at, ModuleBody) else []
                sites = [one for one in self.sites.calls_from(at)
                         if not any(low <= one.site.span.line <= high for low, high in arms)]  # fmt: skip
                written = [table for _span, table in self._written.get(at, ())]
            held = _Direct({one for one in written if one is not None}, None in written, [], [])
            for site in sites:
                for outcome in site.outcomes:
                    held.lands += [target.def_ for target in outcome.targets]
                    if outcome.open:
                        closing, lands = self._closed(site, outcome.open)
                        held.opens.append((site, closing))
                        held.lands += lands
            self._read[at] = held
        return self._read[at]

    def _closed(self, site: CallSite, why: str) -> tuple[str, list[DefKey]]:
        """How an open call is closed (the module), and the defs it may land at by its name."""
        callee = site.callee or {}
        if site.site.kind not in _WRITTEN_CALLS:
            return BY_USE, []
        if site.site.kind == "handed" or why != _NO_CLASS:
            return OPEN, []
        if callee.get("node") == "Name" and callee["id"] in stdlib_facts.DUNDERS_RUN:
            names = _run_by(str(callee["id"]))
            if not names:
                return BY_USE, []
        elif callee.get("node") == "Attribute":
            names = {str(callee["attr"])}
        else:
            return OPEN, []
        return self._by_name(names)

    def _by_name(self, names: set[str]) -> tuple[str, list[DefKey]]:
        """Every def that a method of one of *names* may be; open where an attribute of the name is stored, or the name
        runs a statement it is handed."""
        if names & self._stored or names & self._runners:
            return OPEN, []
        return BY_NAME, [key for name in sorted(names) for key in (
            *self._named.get(name, ()), *(init for cls in self._classes.get(name, ()) for init in self._inits(cls)))]

    def _inits(self, cls: DefKey) -> list[DefKey]:
        """The ``__init__``s that making an object of *cls* may run, its own and those above it; the other methods it
        runs, ``__new__`` among them, are special and asked themselves."""
        inits = (DefKey(one.module, f"{one.qualname}.__init__", 0) for one in (cls, *self._bases.above(cls)))
        return [one for one in inits if one in self.index.records]


def followed_tables(histories: Iterable[Any], tables: Iterable[Any]) -> frozenset[str]:
    """The tables whose rows' past a followed HistoryOf keeps, and those histories' own: by the records of the build."""
    followed = [one for one in histories if one.followed]
    owners = {one.attribute.owner.qualname for one in followed}
    return frozenset((*(one.table.name for one in followed),
                      *(str(one.name).lower() for one in tables if one.rows_of in owners)))  # fmt: skip


def stamp(hits: Collection[Hit], followed: Collection[str]) -> Optional[C.CensusStamp]:
    """The census of *hits*, with the premise's verdict over the *followed* tables; None where none is followed."""
    if not followed:
        return None
    broken = any(one.form == OPEN or one.unread or {*followed, NOT_READ} & set(one.tables) for one in hits)
    verdict = C.Verdict(C.UNCALLED_WRITES_NOT, C.BROKEN if broken else C.HOLDS)
    said = tuple({"module": one.module, "line": one.line, "form": one.form,
                  **({"def": one.def_, "tables": list(one.tables), "unread": one.unread} if one.form in ASKED else {}),
                  **({"def": one.def_, "base": one.base} if one.form == UNKNOWN_BASE else {})}
                 for one in sorted(hits))  # fmt: skip
    return C.CensusStamp(C.UNCALLED_CODE, C.OVER[C.UNCALLED_CODE], FORMS, C.BOUNDARIES[C.UNCALLED_CODE], len(said),
                         said, premises=(verdict,))  # fmt: skip


# --- the source -------------------------------------------------------------------------------------------------------


def _within(span: Span, at: Span) -> bool:
    return (at.line, at.col) <= (span.line, span.col) and (span.end_line, span.end_col) <= (at.end_line, at.end_col)


def _is_exception(name: str) -> bool:
    held = getattr(builtins, name.removeprefix("builtins."), None) if name.startswith("builtins.") else None
    return isinstance(held, type) and issubclass(held, BaseException)


def _special(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _run_by(builtin: str) -> set[str]:
    """The names that *builtin* calls on a value it is handed, the special methods apart: ``dict`` its ``keys``."""
    chains = [*stdlib_facts.DUNDERS_RUN[builtin], *stdlib_facts.ALSO_RUN.get(builtin, ()),
              *(chain for (name, _keyword), chains in stdlib_facts.KEYWORD_RUNS.items() if name == builtin
                for chain in chains)]  # fmt: skip
    return {name for chain in chains for name in chain if not _special(name)}


def _main_arms(tree: ast.Module) -> list[tuple[int, int]]:
    """The lines of each ``if __name__ == "__main__":`` body, which an import does not run."""
    return [(one.body[0].lineno, one.body[-1].end_lineno or 0) for one in ast.walk(tree) if isinstance(one, ast.If)
            and ast.unparse(one.test) in ("__name__ == '__main__'", "'__main__' == __name__")]  # fmt: skip


def _stored_names(trees: Iterable[ast.Module]) -> Iterator[str]:
    """The names by which some code stores an attribute: a target's, a class's in its body, ``setattr``'s constant."""
    for tree in trees:
        for one in ast.walk(tree):
            if isinstance(one, ast.Attribute) and not isinstance(one.ctx, ast.Load):
                yield one.attr
            elif isinstance(one, ast.ClassDef):
                for held in one.body:
                    if isinstance(held, ast.Assign) or (isinstance(held, ast.AnnAssign) and held.value is not None):
                        for target in held.targets if isinstance(held, ast.Assign) else [held.target]:
                            yield from (two.id for two in ast.walk(target) if isinstance(two, ast.Name))
            elif isinstance(one, ast.Call) and base_name(one.func) in ("setattr", "__setattr__"):
                yield from (two.value for two in one.args
                            if isinstance(two, ast.Constant) and isinstance(two.value, str))  # fmt: skip
