"""Where Python may call code from: the map's ``CallSite`` records (spec v0.8 section 2; design p216 section 5).

Step 4 of the rebuild builds them on today's resolver, beside the old reach record.  This part reads the sites from
the source alone: each place a call may start, with its :class:`SiteKey` and its scope.

**Scopes** are Python's (spec 2.1): a function's or a lambda's body is its :class:`DefKey`, a class's body its
:class:`ClassBody`, a module's its :class:`ModuleBody`.  What runs when a ``def`` or ``class`` statement runs --
decorators, default values, bases and class keywords, and annotations where they are evaluated -- belongs to the scope
around it.  A comprehension's sites are its enclosing scope's.  An annotation is evaluated unless the module imports
``annotations`` from ``__future__``, and a local variable's annotation in a function never is.

**Kinds built here**, as today's reach record builds them (``reach.graph``):

- ``call``: every call, at the call's Span;
- ``decorate``: each decorator applied, at the decorator's Span (``@d(1)`` is a ``call`` and a ``decorate`` there);
- ``handed``: a name, an attribute or a lambda handed to a call -- an argument, a keyword's value, or an item of a
  list, tuple or set display or a dict display's value handed -- at the value's Span: a site only where the resolver
  places the value (part 2);
- ``setattr``: an attribute stored -- the ``Attribute``'s Span -- and ``setattr(o, name, v)``, at the call's Span;
- ``operator:<dunder>``: each dunder an operator may run, where a corpus class defines it, at the ``BinOp``'s,
  ``UnaryOp``'s or ``AugAssign``'s Span;
- ``enter`` / ``exit``: a ``with`` item's manager, where a corpus class defines the dunder, at the item's
  ``context_expr`` Span.

The kinds that need the receiver's type to count (``getattr``, comparisons, ``format``, ...) come with mypy's types
(step 6).
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Optional, Union

from bamboo.codemap.core import callfacts, closing, keys, reach, stdlib_facts
from bamboo.codemap.core import calls as C
from bamboo.codemap.core.corpus import KEY_ATTRIBUTE, DefIndex, DefRecord, span_of
from bamboo.codemap.core.keys import (
    ClassBody,
    DefKey,
    Module,
    ModuleBody,
    Scope,
    SiteKey,
    Span,
)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_HANDED = (ast.Name, ast.Attribute, ast.Lambda)
_DISPLAYS = (ast.List, ast.Tuple, ast.Set)


@dataclass(frozen=True, eq=False)
class Site:
    """A place in the source where Python may call code, before the resolver reads it.

    - *node*: the call, the decorator, the value handed, the attribute stored (or the ``setattr`` call), the operation,
      or the ``with`` item's manager;
    - *receiving*: for ``handed``, the call the value is handed to;
    - *operand*: the object whose dunder runs (``setattr``, ``operator:*``, ``enter`` / ``exit``);
    - *dunder* and *arguments*: the dunder and what it is given (an operator's other operand; a store's name and
      value, the value ``None`` where the statement gives none: an unpacking, a ``for`` target);
    - *placed_in*: the function today's resolver reads the site's names in -- the innermost ``def`` around it, a
      lambda's included; at a module's top (a class body there too) the module's tree, as the resolver reads a
      module's own body (``Types._of_name``).  A lambda's site is placed as its function's call, as today.
    """

    key: SiteKey
    scope: Scope
    node: ast.AST
    receiving: Optional[ast.Call] = None
    operand: Optional[ast.expr] = None
    dunder: Optional[str] = None
    arguments: tuple[Optional[ast.expr], ...] = ()
    placed_in: Optional[ast.AST] = None
    operation: Optional[ast.AST] = None  # operator, enter / exit: the operation or the ``with`` statement


def defined_methods(index: DefIndex) -> frozenset[str]:
    """The names the corpus's classes define as methods: a dunder's site counts only where one is."""
    return frozenset(record.name for record in index.records.values() if isinstance(record.parent, ClassBody))


def sites(index: DefIndex, module: Module, defined: frozenset[str]) -> list[Site]:
    """Every site of *module*, in the dump's order (spec 2.2: path, line, col, end line, end col, kind).  *defined* is
    :func:`defined_methods`'s answer."""
    tree = index.trees[module]
    walk = _Walk(module, defined, evaluated=not _future_annotations(tree))
    walk.statements(tree.body, ModuleBody(module), False, tree)
    return sorted(walk.found, key=lambda site: _order(site.key))


def _order(key: SiteKey) -> tuple[int, int, int, int, str]:
    span = key.span
    return (span.line, span.col, span.end_line, span.end_col, key.kind)


def _future_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(statement, ast.ImportFrom)
        and statement.module == "__future__"
        and any(alias.name == "annotations" for alias in statement.names)
        for statement in tree.body
    )


def _key(node: ast.AST) -> DefKey:
    key = getattr(node, KEY_ATTRIBUTE, None)
    if not isinstance(key, DefKey):
        raise ValueError(f"a definition without its key at line {getattr(node, 'lineno', '?')}")
    return key


class _Walk:
    """One module's walk: each node visited once, with the scope it runs in."""

    def __init__(self, module: Module, defined: frozenset[str], evaluated: bool) -> None:
        self.module = module
        self.defined = defined
        self.evaluated = evaluated
        self.found: list[Site] = []
        self.func: Optional[ast.AST] = None  # the innermost ``def`` around the node visited, else the module
        self._decorated: Optional[ast.AST] = None  # the def or class whose decorators are being read

    def site(self, node: ast.AST, kind: str, scope: Scope, **parts: object) -> None:
        key = SiteKey(span_of(self.module, node), kind)
        self.found.append(Site(key, scope, node, placed_in=self.func, **parts))  # type: ignore[arg-type]

    # --- scopes -------------------------------------------------------------------------------------------------

    def statements(self, body: list[ast.stmt], scope: Scope, in_function: bool, func: Optional[ast.AST]) -> None:
        held, self.func = self.func, func
        for statement in body:
            self.node(statement, scope, in_function)
        self.func = held

    def node(self, node: ast.AST, scope: Scope, in_function: bool) -> None:
        if isinstance(node, _FUNCTIONS):
            self._decorated = node
            self._header(node, scope, in_function)
            self.statements(node.body, _key(node), True, node)
        elif isinstance(node, ast.ClassDef):
            self._decorated = node
            self._decorators(node.decorator_list, scope, in_function)
            for part in (*node.bases, *(keyword.value for keyword in node.keywords)):
                self.node(part, scope, in_function)
            self.statements(node.body, ClassBody(_key(node)), False, self.func)
        elif isinstance(node, ast.Lambda):
            self._defaults(node.args, scope, in_function)
            self.node(node.body, _key(node), in_function=True)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            self._assignment(node, scope, in_function)
        else:
            self._sites(node, scope)
            for child in ast.iter_child_nodes(node):
                self.node(child, scope, in_function)

    def _header(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef], scope: Scope, in_function: bool) -> None:
        """What a ``def`` statement runs in *scope*: decorators, defaults, and annotations where evaluated."""
        self._decorators(node.decorator_list, scope, in_function)
        self._defaults(node.args, scope, in_function)
        if self.evaluated:
            arguments = node.args
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                if argument.annotation is not None:
                    self.node(argument.annotation, scope, in_function)
            for extra in (arguments.vararg, arguments.kwarg):
                if extra is not None and extra.annotation is not None:
                    self.node(extra.annotation, scope, in_function)
            if node.returns is not None:
                self.node(node.returns, scope, in_function)

    def _decorators(self, decorators: list[ast.expr], scope: Scope, in_function: bool) -> None:
        for decorator in decorators:
            self.site(decorator, "decorate", scope, operation=self._decorated)
            self.node(decorator, scope, in_function)

    def _defaults(self, arguments: ast.arguments, scope: Scope, in_function: bool) -> None:
        for default in (*arguments.defaults, *(one for one in arguments.kw_defaults if one is not None)):
            self.node(default, scope, in_function)

    def _assignment(
        self, node: Union[ast.Assign, ast.AugAssign, ast.AnnAssign], scope: Scope, in_function: bool
    ) -> None:
        """An assignment: a target attribute is stored with the statement's value; an annotation runs where it is
        evaluated (not in a function)."""
        targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
        if isinstance(node, ast.AugAssign):
            self._operation(node, node.target, node.value, scope)
        if isinstance(node, ast.AnnAssign) and self.evaluated and not in_function:
            self.node(node.annotation, scope, in_function)
        for target in targets:
            if isinstance(target, ast.Attribute):
                self.site(
                    target, "setattr", scope, operand=target.value, arguments=(ast.Constant(target.attr), node.value)
                )
                self.node(target.value, scope, in_function)
            else:
                self.node(target, scope, in_function)
        if node.value is not None:
            self.node(node.value, scope, in_function)

    # --- sites --------------------------------------------------------------------------------------------------

    def _sites(self, node: ast.AST, scope: Scope) -> None:
        if isinstance(node, ast.Call):
            self.site(node, "call", scope)
            self._handed(node, scope)
            written = callfacts.named_write(node)
            if written is not None and written.form == callfacts.NAMED_BUILTIN and written.value is not None:
                self.site(node, "setattr", scope, operand=written.holder, arguments=(written.name, written.value))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            self.site(node, "setattr", scope, operand=node.value, arguments=(ast.Constant(node.attr), None))
        elif isinstance(node, ast.BinOp):
            self._operation(node, node.left, node.right, scope)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in callfacts.OPERATOR_DUNDERS:
            dunder = callfacts.OPERATOR_DUNDERS[type(node.op)][0]
            if dunder in self.defined:
                self.site(node, f"operator:{dunder}", scope, operand=node.operand, dunder=dunder, operation=node)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            enter, leave = ("__aenter__", "__aexit__") if isinstance(node, ast.AsyncWith) else ("__enter__", "__exit__")
            for item in node.items:
                for kind, dunder, given in (("enter", enter, 0), ("exit", leave, 3)):
                    if dunder in self.defined:
                        none = tuple(ast.Constant(value=None) for _ in range(given))
                        manager = item.context_expr
                        self.site(
                            manager, kind, scope, operand=manager, dunder=dunder, arguments=none, operation=node
                        )

    def _operation(self, node: Union[ast.BinOp, ast.AugAssign], left: ast.expr, right: ast.expr, scope: Scope) -> None:
        """``a * b`` runs ``a.__mul__(b)``, and ``b.__rmul__(a)`` where that gives nothing back; ``a *= b`` runs
        ``a.__imul__(b)`` first."""
        if type(node.op) not in callfacts.OPERATOR_DUNDERS:
            return
        forward, reflected, inplace = callfacts.OPERATOR_DUNDERS[type(node.op)]
        runs = [(forward, left, right), (reflected, right, left)]
        if isinstance(node, ast.AugAssign):
            runs.insert(0, (inplace, left, right))
        for dunder, operand, other in runs:
            if dunder in self.defined:
                self.site(
                    node,
                    f"operator:{dunder}",
                    scope,
                    operand=operand,
                    dunder=dunder,
                    arguments=(other,),
                    operation=node,
                )

    def _handed(self, call: ast.Call, scope: Scope) -> None:
        for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
            value = argument.value if isinstance(argument, ast.Starred) else argument
            items: list[ast.expr]
            if isinstance(value, _DISPLAYS):
                items = [one.value if isinstance(one, ast.Starred) else one for one in value.elts]
            elif isinstance(value, ast.Dict):
                items = list(value.values)
            else:
                items = [value]
            for item in items:
                if isinstance(item, _HANDED):
                    self.site(item, "handed", scope, receiving=call)


# --- the records (spec 2.2) ---------------------------------------------------------------------------------------

MODES = ("inline", "callback", "thread", "process", "request", "unread")

#: Today's resolver's reasons for placing nothing (or not only what it names), as the record's codes (design 5.3).
PLACING = {
    C.UNPLACED_OUTSIDE: "outside",
    C.UNPLACED_RECEIVER: "receiver-undeclared",
    C.UNPLACED_FORWARDED: "forwarded-getattr",
    C.UNPLACED_NO_METHOD: "no-method",
    C.UNPLACED_GETATTRIBUTE: "getattribute-may-supply",
    C.UNPLACED_DYNAMIC: "dynamic",
    C.UNPLACED_NAME: "name-not-function",
    C.UNPLACED_NO_INIT: "no-init-in-corpus",
    C.UNPLACED_BY_MODULE: "by-module",
    C.UNPLACED_OPEN: "open",
}

#: A handed value's mode until the receiving callee's table is read (step 4, part 4).
HANDED_MODE = "callback"

if set(PLACING.values()) != set(closing.PLACING_CODES):
    raise RuntimeError("the placing codes and the resolver's reasons differ")

#: A leaf reading (today's ``reach.Leaves``): for a call already placed, ``("database", assumption)`` or
#: ``("hole", why)``, else ``None``; and the rule a database leaf met (``panda:sql-runner:<method>``, ``name:cur``).
Leaves = Callable[[str, ast.AST, ast.Call, C.Placed], Optional[tuple[str, str]]]
DatabaseRule = Callable[[ast.Call, C.Placed, str], str]


@dataclass(frozen=True, slots=True)
class Target:
    """A definition a site's call runs, how, and under which rule where Python's resolution alone does not place it."""

    def_: DefKey
    runs_as: tuple[DefKey, ...] = ()
    mode: str = "inline"
    rule: Optional[str] = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"not a mode: {self.mode!r}")


@dataclass(frozen=True, slots=True)
class Closed:
    """A rule that closes a site's way on: ``premise`` where Python guarantees it, ``assumption`` otherwise."""

    by: str
    name: str
    rule: str

    def __post_init__(self) -> None:
        if closing.rule(self.name).by != self.by:
            raise ValueError(f"{self.name} is a {closing.rule(self.name).by}, not a {self.by}")


@dataclass(frozen=True, slots=True)
class Outcome:
    """Where a site's call goes for one group of the classes ``self`` can be (spec 2.2)."""

    for_classes: tuple[DefKey, ...] = ()
    targets: tuple[Target, ...] = ()
    placing: Optional[str] = None
    closed: Optional[Closed] = None
    open: Optional[str] = None
    raised: Optional[str] = None

    def __post_init__(self) -> None:
        if self.placing is not None and self.placing not in closing.PLACING_CODES:
            raise ValueError(f"not a placing code: {self.placing!r}")
        if self.open is not None and self.open not in closing.OPEN_REASONS:
            raise ValueError(f"not an open reason: {self.open!r}")


@dataclass(frozen=True, slots=True)
class CallSite:
    """A site and where its call goes.  The callee's expression (spec 7.2) is read as names and attributes only
    (:func:`expr_json`); the evaluator's full reading comes at step 9a."""

    site: SiteKey
    scope: Scope
    outcomes: tuple[Outcome, ...]
    callee: Optional[dict[str, Any]] = field(default=None, compare=False)  # JSON of spec 7.2's Expr, as far as read


class Builder:
    """Every site of the corpus with its outcomes, on today's resolver (*calls*) and the definition index built on the
    same trees (*index*: a site's nodes are the resolver's, so its readings are the ones the reach record has)."""

    def __init__(
        self,
        calls: C.Calls,
        index: DefIndex,
        leaves: Optional[Leaves] = None,
        database_rule: Optional[DatabaseRule] = None,
        sends: Iterable[tuple[str, ast.Call, ast.AST, str]] = (),
        late_database: Optional[dict[tuple[str, int], str]] = None,
    ) -> None:
        self.calls = calls
        self.types = calls.types
        self.index = index
        self.leaves = leaves
        self.database_rule = database_rule
        self.receivers = reach._Receivers(calls, leaves)
        #: ``(file, line)`` -> the assumption: a call the layer above reads as the database only once every
        #: function's records are, where *leaves* left its statement unread (PanDA's ``objects.attach``: a runner
        #: running what its function's callees put, ``runner_runs_callees_sql``; design 5.2).
        self._late = dict(late_database or {})
        #: Each request the corpus's client sends, by its call's Span: the server's handlers of its route (design
        #: 5.1 ``sent``; *sends* are ``(file, call, handler, route)``, the handler its function's node, the route
        #: ``"<version> <route>"``).
        self._sent: dict[Span, list[DefKey]] = {}
        #: Each send's route by its call's Span and handler: today's sent edge's callee, for ``core.view.Spelled``
        #: only (interim, in memory, never dumped; deleted at step 9 with :attr:`texts`).
        self.routes: dict[tuple[Span, DefKey], str] = {}
        for file, call, handler, route in sends:
            module = index.module_at(file)
            key = getattr(handler, KEY_ATTRIBUTE, None)
            if isinstance(module, Module) and isinstance(key, DefKey):
                span = span_of(module, call)
                held = self._sent.setdefault(span, [])
                if key not in held:
                    held.append(key)
                self.routes.setdefault((span, key), route)
        self.defined = defined_methods(index)
        self.report: Counter[str] = Counter()
        #: Each kept site's callee as today's record cut it (``reach._cut``), for ``core.view.Spelled`` only: interim,
        #: in memory, never dumped (deleted at step 9).
        self.texts: dict[SiteKey, str] = {}
        #: The rules *leaves* named a call the database by (and *late_database*'s): ``ReachNode.database``'s lines.
        self.database_names: set[str] = set()
        #: Each kept call site's file and Site, so :meth:`reclose` can build it again.
        self._kept: dict[SiteKey, tuple[str, Site]] = {}
        #: The calls made for decorators, kept: the resolver keeps a placing by the call's id.
        self._made: list[ast.Call] = []
        self._selves: dict[DefKey, list[tuple[str, ast.ClassDef]]] = {}

    def build(self) -> list[CallSite]:
        found: list[CallSite] = []
        for module in sorted(self.index.trees, key=lambda one: (one.corpus.system, one.corpus.distribution, one.path)):
            for site in sites(self.index, module, self.defined):
                outcomes = self._with_sent(site, self.outcomes(module.path, site))
                if outcomes:
                    found.append(CallSite(site.key, site.scope, outcomes, expr_json(module, _callee(site))))
                    self.report[f"sites:{site.key.kind.partition(':')[0]}"] += 1
                    self.texts[site.key] = reach._cut(_text_node(site))
                    if site.key.kind == "call":
                        self._kept[site.key] = (module.path, site)
        return found

    def reclose(self, found: list[CallSite], late: dict[tuple[str, int], str]) -> list[CallSite]:
        """*found* with each call on a line of *late* built again under it: a call the layer above reads as the
        database only once every function's records are (``late_database``; PanDA's ``objects.attach``)."""
        self._late = dict(late)
        rebuilt: list[CallSite] = []
        for one in found:
            held = self._kept.get(one.site)
            if held is not None and (held[0], one.site.span.line) in self._late:
                file, site = held
                one = replace(one, outcomes=self._with_sent(site, self._call(file, site, cast_call(site.node))))
            rebuilt.append(one)
        return rebuilt

    def _with_sent(self, site: Site, outcomes: tuple[Outcome, ...]) -> tuple[Outcome, ...]:
        """A send's call runs the server's handler of its route in another process, the sender waiting for the reply:
        ``Target{handler, mode request, rule panda:sent}`` on each of the call's outcomes (spec 2.4)."""
        handlers = self._sent.get(site.key.span) if site.key.kind == "call" else None
        if not handlers:
            return outcomes
        sent = tuple(Target(handler, (), "request", "panda:sent") for handler in handlers)
        return tuple(
            replace(one, targets=one.targets + tuple(t for t in sent if t not in one.targets)) for one in outcomes
        )

    def outcomes(self, file: str, site: Site) -> tuple[Outcome, ...]:
        """*site*'s outcomes; none where the site is no site after all -- a value handed that names no definition, an
        implicit dunder that lands at no corpus definition of it (today's record keeps neither)."""
        kind = site.key.kind
        if kind == "call":
            return self._call(file, site, cast_call(site.node))
        if kind == "decorate":
            if self._outside_factory(file, site):
                rule = "python:outside-value"
                return (Outcome(placing="dynamic", closed=self._closed(closing.OUTSIDE_RETURNS_OUTSIDE, rule)),)
            if self._accessor(site):
                rule = "python:builtin-runs-no-corpus-code"
                return (Outcome(closed=self._closed(closing.BUILTIN_RUNS_NO_CORPUS_CODE, rule)),)
            return self._call(file, site, self._decorator_call(site.node), leaves=False)
        if kind == "handed":
            return self._handed(file, site)
        return self._implicit(file, site)

    # --- calls ------------------------------------------------------------------------------------------------

    def _call(self, file: str, site: Site, call: ast.Call, leaves: bool = True) -> tuple[Outcome, ...]:
        func = site.placed_in
        assert func is not None, "the walk places every site: in its def, else in its module's tree"
        try:
            placed = self.calls.callees(file, func, call)  # type: ignore[arg-type]
            leaf = self.leaves(file, func, call, placed) if leaves and self.leaves is not None else None
        except Exception as error:  # noqa: BLE001 -- a failure is the site's raised outcome, not the build's end
            return (Outcome(raised=type(error).__name__),)
        if leaf is not None:
            kind, said = leaf
            late = self._late.get((file, call.lineno))
            if kind != "database" and late is not None and said.startswith(reach.HOLE_STATEMENT_NOT_READ):
                kind, said = "database", late
            if kind == "database":
                self.database_names.add(said)
                rule = self.database_rule(call, placed, said) if self.database_rule is not None else f"panda:{said}"
                return (Outcome(closed=self._closed(said, rule)),)
            return (Outcome(open="statement-not-read"),)
        objects = self._objects(file, func)
        found: list[Outcome] = []
        for for_classes, bound in self._groups(file, func, C._reads_self(call)):
            try:
                if bound:
                    placed = self.calls.callees(file, func, call, bound)  # type: ignore[arg-type]
                placing = self._placed(placed, for_classes)
                outcome = self._close(file, func, call, placed, placing, list(bound) or objects)
            except Exception as error:  # noqa: BLE001
                found.append(Outcome(for_classes, raised=type(error).__name__))
                continue
            found.append(outcome)
        return tuple(found)

    def _outside_factory(self, file: str, site: Site) -> bool:
        """Whether *site* decorates with the value a call placed outside the corpus returns (``@dataclass(...)``,
        ``@functools.wraps(f)``, ``@lru_cache(...)``): outside code's value (tmaeno, T11 item 3)."""
        if not isinstance(site.node, ast.Call):
            return False
        try:
            placed = self.calls.callees(file, site.placed_in, site.node)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001 -- not read as outside: the decorate site is placed as any
            return False
        return not placed.targets and placed.unplaced == C.UNPLACED_OUTSIDE

    def _accessor(self, site: Site) -> bool:
        """Whether *site* decorates a property's accessor with the property's own method (``@x.setter``)."""
        decorator, decorated = site.node, site.operation
        if not (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in stdlib_facts.PROPERTY_ACCESSORS
            and isinstance(decorator.value, ast.Name)
            and decorated is not None
        ):
            return False
        record = self.index.record_of(decorated)
        return record is not None and record.accessor != "none" and record.name == decorator.value.id

    # --- closing rules (design 5.2) -----------------------------------------------------------------------------

    def _closed(self, name: str, rule: str) -> Closed:
        return Closed(closing.rule(name).by, name, rule)

    def _close(
        self,
        file: str,
        func: Optional[ast.AST],
        call: ast.Call,
        placed: C.Placed,
        outcome: Outcome,
        selves: list[tuple[str, ast.ClassDef]],
    ) -> Outcome:
        """Today's ``reach._close``, each close named and each silent return a closed outcome (design 5.2's table)."""
        reason, called = placed.unplaced, call.func
        if outcome.targets:
            if reason:
                return replace(outcome, open="may-land-elsewhere" if reason == C.UNPLACED_OPEN else PLACING[reason])
            return outcome
        attr = getattr(called, "attr", "")
        outside = closing.OUTSIDE_CALLS_BACK_ONLY_HANDED
        reads_receiver = reason == C.UNPLACED_RECEIVER or (reason == C.UNPLACED_OUTSIDE and attr in reach._PUTS)
        if reads_receiver and isinstance(called, ast.Attribute):
            kind, _detail = self.receivers.of(file, func, called.value)  # type: ignore[arg-type]
            if kind == reach._QUEUE and attr in reach._PUTS:
                if reach._given_back(self.calls, file, func, call):  # type: ignore[arg-type]
                    return replace(outcome, closed=self._closed(closing.QUEUE_GIVEN_BACK, "python:queue-given-back"))
                return replace(outcome, open="queue-may-carry-work")
            if reason == C.UNPLACED_OUTSIDE or kind in (reach._BUILTIN, reach._QUEUE):
                return replace(outcome, closed=self._closed(outside, "python:outside-receiver"))
            if kind == reach._OUTSIDE:
                return replace(outcome, closed=self._closed(closing.OUTSIDE_RETURNS_OUTSIDE, "python:outside-value"))
            if attr not in self.defined:
                return replace(outcome, closed=self._closed(closing.NO_RUNTIME_METHODS, f"name:{attr}"))
            return replace(outcome, open=outcome.placing)
        if reason == C.UNPLACED_OUTSIDE:
            return replace(outcome, closed=self._closed(outside, "python:outside-receiver"))
        if reason == C.UNPLACED_NO_INIT:
            return self._no_init(file, called, outcome)
        if reason == C.UNPLACED_NAME:
            if isinstance(called, ast.Name) and self.types.is_builtin(file, func, called.id):  # type: ignore[arg-type]
                return self._builtin(outcome, called.id, call)
            return replace(outcome, open="local-called")
        if reason == C.UNPLACED_NO_METHOD:
            asked = reach._asked(self.calls, file, func, call, selves)  # type: ignore[arg-type]
            if (
                attr == callfacts.START
                and any(self.types.method(*one, callfacts.RUN) is not None for one in asked)
                and any(self.types.built_outside(*one) for one in asked)
            ):
                return replace(outcome, open="outside-start")
            if reach._outside_base(self.types, asked):
                return replace(outcome, closed=self._closed(outside, "python:outside-base"))
            return replace(outcome, closed=self._closed(closing.NO_RUNTIME_METHODS, f"name:{attr}"))
        if not reason:
            self.report["placed-nowhere"] += 1  # a defect: the build report gives its count (tmaeno, T11)
            return Outcome(outcome.for_classes, raised=closing.PLACED_NOWHERE)
        return replace(outcome, open="may-land-elsewhere" if reason == C.UNPLACED_OPEN else outcome.placing)

    def _no_init(self, file: str, called: ast.expr, outcome: Outcome) -> Outcome:
        """A class built with no ``__init__`` in the corpus (tmaeno, T11 item 3): ``object.__init__`` runs where no
        decorator made the class; a dataclass's generated ``__init__`` is a premise only where it runs no corpus code,
        else the outcome stays open; another decorated class, or one built outside, is the outside assumption.

        None of the three closes a class whose construction runs corpus code besides ``__init__`` -- a corpus
        ``__new__`` in its MRO, or a metaclass that is a corpus class with ``__call__``: Python runs those, not code
        outside.  Its outcome stays open (tmaeno, 2026-12-06); step 6 names them as targets."""
        outside = closing.OUTSIDE_CALLS_BACK_ONLY_HANDED
        built = self.types.class_named(file, called)
        if built is not None and self._constructs_through_corpus(*built):
            self.report["construct-through-corpus-open"] += 1
            return replace(outcome, open="no-init-in-corpus")
        if built is None or self.types.built_outside(*built):
            return replace(outcome, closed=self._closed(outside, "python:outside-init"))
        if not built[1].decorator_list:
            return replace(outcome, closed=self._closed(closing.OBJECT_INIT_RUNS_NOTHING, "python:object-init"))
        if not self._is_dataclass(*built):
            return replace(outcome, closed=self._closed(outside, "python:outside-init"))
        if self._dataclass_init_runs_no_corpus_code(*built):
            rule = "python:dataclass-init"
            return replace(outcome, closed=self._closed(closing.DATACLASS_INIT_RUNS_NO_CORPUS_CODE, rule))
        self.report["dataclass-init-open"] += 1
        return replace(outcome, open="no-init-in-corpus")

    def _constructs_through_corpus(self, file: str, cls: ast.ClassDef) -> bool:
        """Whether building *cls* runs corpus code besides ``__init__``: a ``__new__`` a corpus class in its MRO
        binds, or a metaclass one of them names that is a corpus class binding ``__call__`` in its MRO -- or that
        is neither outside nor a class this reads, so may be one."""
        for where, holder in self.types.mro(file, cls):
            if "__new__" in _bound_names(holder):
                return True
            for keyword in holder.keywords:
                if keyword.arg != "metaclass":
                    continue
                meta = self.types.class_named(where, keyword.value)
                if meta is None:
                    if not self._outside_name(where, keyword.value):
                        return True
                elif any("__call__" in _bound_names(one) for _file, one in self.types.mro(*meta)):
                    return True
        return False

    def _is_dataclass(self, file: str, cls: ast.ClassDef) -> bool:
        named = [
            self.types.library_class(file, one.func if isinstance(one, ast.Call) else one) for one in cls.decorator_list
        ]
        return ("dataclasses", "dataclass") in named

    def _dataclass_init_runs_no_corpus_code(self, file: str, cls: ast.ClassDef) -> bool:
        """The four conditions of the premise ``dataclass_init_runs_no_corpus_code`` (spec v0.13 2.4): no
        ``__post_init__`` and, unless frozen (a frozen one sets with ``object.__setattr__``), no ``__setattr__``
        that a corpus class in the MRO binds; over the fields ``dataclasses.fields`` reads (AB1) -- the annotated
        names of the class and its dataclass bases, not ``ClassVar``, a class's replacing its base's -- no
        ``default_factory`` that may be a corpus callable and no default that may be a corpus data descriptor (its
        ``__set__`` runs, frozen or not).  What the source cannot show safe fails: a premise holds only where Python
        guarantees it."""
        frozen = any(
            isinstance(one, ast.Call)
            and any(
                keyword.arg == "frozen" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for keyword in one.keywords
            )
            for one in cls.decorator_list
        )
        mro = self.types.mro(file, cls)
        for _where, holder in mro:
            bound = _bound_names(holder)
            if "__post_init__" in bound or (not frozen and "__setattr__" in bound):
                return False
        fields: dict[str, tuple[str, Optional[ast.expr]]] = {}
        for where, holder in reversed(mro):
            if holder is not cls and not self._is_dataclass(where, holder):
                continue
            for statement in holder.body:
                if (
                    isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                    and not self._class_var(where, statement.annotation)
                ):
                    fields[statement.target.id] = (where, statement.value)
        return all(value is None or self._field_runs_no_corpus_code(where, value) for where, value in fields.values())

    def _class_var(self, file: str, annotation: ast.expr) -> bool:
        """Whether *annotation* is ``typing.ClassVar`` or a subscript of it: the name is no field."""
        named = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        return self.types.library_class(file, named) == ("typing", "ClassVar")

    def _field_runs_no_corpus_code(self, file: str, value: ast.expr) -> bool:
        """Whether the field whose class-body value is *value* is shown to run no corpus code in the generated
        ``__init__``: a literal; an object of a corpus class with no ``__set__`` in its MRO; ``dataclasses.field``
        whose ``default`` is so and whose ``default_factory`` is a builtin or a name from outside (T12: only a
        corpus callable fails).  Any other value may be a corpus data descriptor, any other factory a corpus
        callable."""
        try:
            ast.literal_eval(value)
            return True
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            pass
        if not isinstance(value, ast.Call):
            return False
        if self.types.library_class(file, value.func) == ("dataclasses", "field"):
            for keyword in value.keywords:
                if keyword.arg == "default":
                    safe = self._field_runs_no_corpus_code(file, keyword.value)
                elif keyword.arg == "default_factory":
                    safe = self._outside_name(file, keyword.value)
                else:
                    safe = keyword.arg is not None  # init=, repr=, ...: no code; **kwargs: unread
                if not safe:
                    return False
            return not value.args
        made = self.types.class_named(file, value.func)
        return made is not None and not any("__set__" in _bound_names(base) for _file, base in self.types.mro(*made))

    def _outside_name(self, file: str, value: ast.expr) -> bool:
        """Whether *value* names a builtin no scope binds, or a name (or an attribute of one) imported from
        outside the corpus."""
        root = value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        if root is value and C.is_builtin_at(value, value.id):
            return True
        return self.types.imported_from_outside(file, root.id)

    def _builtin(self, outcome: Outcome, name: str, call: ast.Call) -> Outcome:
        """A builtin name no scope binds, by :func:`stdlib_facts.row` (design 5.2.1)."""
        row = stdlib_facts.row(name, len(call.args))
        if row == stdlib_facts.NO_CORPUS_CODE:
            rule = "python:builtin-runs-no-corpus-code"
            return replace(outcome, closed=self._closed(closing.BUILTIN_RUNS_NO_CORPUS_CODE, rule))
        if row == stdlib_facts.A_DUNDER:
            rule = "assume:builtin-dunder-unchecked"
            return replace(outcome, closed=self._closed(closing.BUILTIN_DUNDER_UNCHECKED, rule))
        if row == stdlib_facts.ANYTHING:
            return replace(outcome, placing="dynamic", open="dynamic")
        self.report[f"builtin-unlisted:{name}"] += 1
        return replace(outcome, open="name-not-function")

    def _decorator_call(self, decorator: ast.AST) -> ast.Call:
        """The call Python makes applying *decorator*: ``d(f)``, its callee the decorator's value."""
        assert isinstance(decorator, ast.expr)
        made = ast.Call(func=decorator, args=[], keywords=[])
        ast.copy_location(made, decorator)
        made.parent = getattr(decorator, "parent", None)  # type: ignore[attr-defined]
        self._made.append(made)
        return made

    def _placed(self, placed: C.Placed, for_classes: tuple[DefKey, ...], want: Optional[str] = None) -> Outcome:
        mode = "thread" if placed.thread else "inline"
        targets = self._targets(placed.targets, mode, want)
        placing = None
        if placed.unplaced:
            placing = PLACING.get(placed.unplaced)
            if placing is None:
                raise ValueError(f"a reason with no code: {placed.unplaced!r}")
        return Outcome(for_classes, targets, placing)

    def _targets(self, found: tuple[C.Target, ...], mode: str, want: Optional[str] = None) -> tuple[Target, ...]:
        targets: list[Target] = []
        for one in found:
            if want is not None and getattr(one.func, "name", None) != want:
                continue
            key = getattr(one.func, KEY_ATTRIBUTE, None)
            if not isinstance(key, DefKey):
                self.report["targets-without-key"] += 1
                continue
            runs_as = tuple(k for _file, cls in one.bound if isinstance(k := getattr(cls, KEY_ATTRIBUTE, None), DefKey))
            target = Target(key, runs_as, mode)
            if target not in targets:
                targets.append(target)
        return tuple(targets)

    def _groups(
        self, file: str, func: Optional[ast.AST], reads_self: bool
    ) -> Iterator[tuple[tuple[DefKey, ...], tuple[tuple[str, ast.ClassDef], ...]]]:
        """``(for_classes, bound)``: once where nothing is read off ``self``, else once per class ``self`` can be,
        as today's reach record groups them (design 5.4)."""
        objects = self._objects(file, func) if reads_self else []
        classes = [getattr(cls, KEY_ATTRIBUTE, None) for _file, cls in objects]
        if not objects or not all(isinstance(one, DefKey) for one in classes):
            yield (), ()
            return
        for one, key in zip(objects, classes, strict=True):
            yield (key,), (one,)  # type: ignore[misc]

    def _objects(self, file: str, func: Optional[ast.AST]) -> list[tuple[str, ast.ClassDef]]:
        """The classes ``self`` can be in *func*: its class and each subclass in the corpus."""
        key = getattr(func, KEY_ATTRIBUTE, None) if func is not None else None
        if not isinstance(key, DefKey):
            return []
        if key not in self._selves:
            owned = self.types.method_class(file, func)  # type: ignore[arg-type]
            self._selves[key] = self.calls.objects_of(owned) if owned is not None else []
        return self._selves[key]

    # --- values handed ----------------------------------------------------------------------------------------

    def _handed(self, file: str, site: Site) -> tuple[Outcome, ...]:
        value, call, func = site.node, site.receiving, site.placed_in
        assert call is not None and isinstance(value, ast.expr)
        try:
            function = callfacts.builtin_function(self.types, file, func, call)  # type: ignore[arg-type]
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        if function is not None and callfacts.builds_nothing(function, call, value):
            return ()  # ``isinstance(x, C)``, ``hasattr(C, name)``: no constructor runs
        groups: list[tuple[tuple[DefKey, ...], tuple[C.Target, ...]]] = []
        if isinstance(value, ast.Lambda):
            groups.append(((), ()))
        else:
            for for_classes, bound in self._groups(file, func, _reads_self_value(value)):
                try:
                    named = self.calls.named_callables(file, func, value, bound)  # type: ignore[arg-type]
                except Exception as error:  # noqa: BLE001
                    return (Outcome(for_classes, raised=type(error).__name__),)
                if named:
                    groups.append((for_classes, named))
        if not groups:
            return ()
        try:
            ways = self._handed_ways(file, func, call, value)
        except Exception as error:  # noqa: BLE001
            return (Outcome(raised=type(error).__name__),)
        found: list[Outcome] = []
        for for_classes, named in groups:
            targets: list[Target] = []
            for mode, rule in ways:
                held = (
                    (Target(_key(value), (), mode, rule),)
                    if isinstance(value, ast.Lambda)
                    else tuple(replace(one, rule=rule) for one in self._targets(named, mode))
                )
                targets.extend(one for one in held if one not in targets)
            unread = any(mode == "unread" for mode, _rule in ways)
            if targets:
                found.append(Outcome(for_classes, tuple(targets), open="handed-mode-unread" if unread else None))
        return tuple(found)

    def _handed_ways(
        self, file: str, func: Optional[ast.AST], call: ast.Call, value: ast.expr
    ) -> list[tuple[str, Optional[str]]]:
        """``(mode, rule)`` for each way the callee of *call* runs *value* handed to it (design 5.5): by the table of
        callees outside the corpus, by what a corpus callee does with its parameter -- one hop -- else ``unread``."""
        keyword = next((one.arg for one in call.keywords if value is one.value), None)
        outside = self._outside_callee(file, func, call)
        if outside is not None:
            mode = stdlib_facts.handed_mode(outside, keyword)
            return [(mode, None)] if mode is not None else [("callback", "assume:outside-handed-callback")]
        placed = self.calls.callees(file, func, call)  # type: ignore[arg-type]
        if not placed.targets:
            if placed.unplaced == C.UNPLACED_OUTSIDE:
                return [("callback", "assume:outside-handed-callback")]
            return [("unread", None)]
        site = C.CallSite(file, func, call)  # type: ignore[arg-type]
        ways: list[tuple[str, Optional[str]]] = []
        for target in placed.targets:
            way = self._parameter_way(file, site, target, value)
            if way not in ways:
                ways.append(way)
        return ways

    def _outside_callee(self, file: str, func: Optional[ast.AST], call: ast.Call) -> Optional[str]:
        """``module.name`` (``module.Class.method`` for a method of an object of such a class) of *call*'s callee
        where it is outside the corpus and named by an import or a builtin; ``None`` otherwise."""
        called = call.func
        if isinstance(called, ast.Name):
            if self.types.is_builtin(file, func, called.id):  # type: ignore[arg-type]
                return f"builtins.{called.id}"
            held = self.types.library_class(file, called)
            return f"{held[0]}.{held[1]}" if held is not None else None
        if not isinstance(called, ast.Attribute):
            return None
        held = self.types.library_class(file, called)
        if held is not None:
            return f"{held[0]}.{held[1]}"
        classes = self.types.library_classes(file, func, called.value)  # type: ignore[arg-type]
        if classes is not None and len(classes) == 1:
            ((module, name),) = classes
            return f"{module}.{name}.{called.attr}"
        return None

    def _parameter_way(
        self, file: str, site: C.CallSite, target: C.Target, value: ast.expr
    ) -> tuple[str, Optional[str]]:
        """What the corpus function *target* does with the parameter *value* is handed to (design 5.5, one hop)."""
        bound = self.calls.handed(site, target)
        names = [name for name, held in bound.items() if held is value]
        if not names:
            return ("unread", None)
        uses = _uses(target.func, names[0])
        if "called" in uses:
            return ("inline", None)
        for inner, keyword in uses.get("handed", []):
            outside = self._outside_callee(target.file, target.func, inner)
            if outside is not None:
                mode = stdlib_facts.handed_mode(outside, keyword)
                return (mode, None) if mode is not None else ("callback", "assume:outside-handed-callback")
        if "stored" in uses:
            return ("callback", "assume:stored-callable-called-later")
        return ("unread", None)

    # --- implicit dunders -------------------------------------------------------------------------------------

    def _implicit(self, file: str, site: Site) -> tuple[Outcome, ...]:
        """A store's ``__setattr__``, an operator's or a ``with``'s dunder: placed as the call Python makes, where it
        lands at a corpus definition of the dunder (today's record keeps no other)."""
        func = site.placed_in
        if site.key.kind == "setattr":
            name, value = site.arguments
            assert name is not None
            implicit = self.calls.stored(site.node, name, value)  # type: ignore[arg-type]
            want = "__setattr__"
        else:
            assert site.operation is not None and site.operand is not None and site.dunder is not None
            arguments = [one for one in site.arguments if one is not None]
            implicit = self.calls.operated(site.operation, site.operand, site.dunder, arguments)
            want = site.dunder
        found: list[Outcome] = []
        for for_classes, bound in self._groups(file, func, C._reads_self(implicit)):
            try:
                placed = self.calls.callees(file, func, implicit, bound)  # type: ignore[arg-type]
            except Exception as error:  # noqa: BLE001 -- today a silent drop; now the site's raised outcome
                found.append(Outcome(for_classes, raised=type(error).__name__))
                continue
            outcome = self._placed(placed, for_classes, want)
            if outcome.targets:
                found.append(Outcome(for_classes, outcome.targets))
        return tuple(found)


def _text_node(site: Site) -> ast.AST:
    """What today's record printed as an edge's or a hole's callee: a call's callee, a value handed, an operation,
    a store, a decorator."""
    if site.key.kind == "call":
        return cast_call(site.node).func
    return site.operation if site.operation is not None else site.node


def cast_call(node: ast.AST) -> ast.Call:
    assert isinstance(node, ast.Call)
    return node


def _bound_names(cls: ast.ClassDef) -> set[str]:
    """The names *cls*'s body binds: by ``def``, or by assigning to a bare name (``__setattr__ = ...``)."""
    bound: set[str] = set()
    for statement in cls.body:
        if isinstance(statement, _FUNCTIONS):
            bound.add(statement.name)
        elif isinstance(statement, ast.Assign):
            bound.update(target.id for target in statement.targets if isinstance(target, ast.Name))
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            bound.add(statement.target.id)
    return bound


def _reads_self_value(value: ast.expr) -> bool:
    """Whether a value handed is read off ``self``, ``cls`` or ``super()`` (today's ``reach._reads_self``)."""
    if not isinstance(value, ast.Attribute):
        return False
    receiver = value.value
    return (isinstance(receiver, ast.Name) and receiver.id in ("self", "cls")) or (
        isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) and receiver.func.id == "super"
    )


def build_index(types: C.Types, corpus_of: "dict[str, object] | None" = None) -> DefIndex:
    """The definition index on the resolver's own trees: each corpus file of *types* as a :class:`Module` of the
    corpus *corpus_of* names for its package (``panda`` / ``panda-server`` by default)."""
    from bamboo.codemap.core.keys import Corpus

    default = Corpus("panda", "panda-server")
    modules = []
    for file in types.corpus_files():
        tree = types.tree(file)
        if tree is None:
            continue
        corpus = (corpus_of or {}).get(file.partition("/")[0], default)
        modules.append((Module(corpus, file), tree))  # type: ignore[arg-type]
    return DefIndex(modules)


_STORING = frozenset({"append", "add", "put", "put_nowait", "insert", "extend", "setdefault", "update", "appendleft"})


def _uses(func: ast.AST, name: str) -> dict[str, list]:
    """How *func* uses its parameter *name*: ``called`` (``name(...)``), ``handed`` (``(call, keyword)`` for each call
    it is handed to), ``stored`` (into an attribute, an item or a container's method)."""
    found: dict[str, list] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == name:
                found.setdefault("called", []).append(node)
            for argument in node.args:
                if isinstance(argument, ast.Name) and argument.id == name:
                    if isinstance(node.func, ast.Attribute) and node.func.attr in _STORING:
                        found.setdefault("stored", []).append(node)
                    else:
                        found.setdefault("handed", []).append((node, None))
            for keyword in node.keywords:
                if isinstance(keyword.value, ast.Name) and keyword.value.id == name:
                    found.setdefault("handed", []).append((node, keyword.arg))
        elif (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Name)
            and node.value.id == name
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(one, (ast.Attribute, ast.Subscript)) for one in targets):
                found.setdefault("stored", []).append(node)
    return found


# --- the records as JSON (spec 2.2; the dump's ``call_sites`` and ``defs``) -------------------------------------


def _callee(site: Site) -> ast.AST:
    """The expression a site calls: a call's callee, a decorator, a value handed; for an implicit dunder the
    attribute stored, the operation, or the ``with`` item's manager."""
    if site.key.kind == "call" and isinstance(site.node, ast.Call):
        return site.node.func
    if site.key.kind == "setattr" and isinstance(site.node, ast.Call):
        return site.node.func
    return site.node


def expr_json(module: Module, node: ast.AST) -> dict[str, Any]:
    """*node* as spec 7.2's ``Expr``, read as names and attributes; anything else ``Other`` (never read as decided)."""
    span = keys.to_json(span_of(module, node)) if hasattr(node, "lineno") else None
    if isinstance(node, ast.Name):
        return {"node": "Name", "span": span, "id": node.id}
    if isinstance(node, ast.Attribute):
        return {"node": "Attribute", "span": span, "value": expr_json(module, node.value), "attr": node.attr}
    return {"node": "Other", "span": span, "ast_type": type(node).__name__}


def site_json(site: CallSite) -> dict[str, Any]:
    return {
        "site": keys.to_json(site.site),
        "scope": keys.to_json(site.scope),
        "callee": site.callee,
        "outcomes": [_outcome_json(one) for one in site.outcomes],
    }


def _outcome_json(outcome: Outcome) -> dict[str, Any]:
    return {
        "for_classes": [keys.to_json(one) for one in outcome.for_classes],
        "targets": [
            {
                "def": keys.to_json(one.def_),
                "runs_as": [keys.to_json(cls) for cls in one.runs_as],
                "mode": one.mode,
                "rule": one.rule,
            }
            for one in outcome.targets
        ],
        "placing": {"reason": outcome.placing} if outcome.placing is not None else None,
        "closed": (
            {"by": outcome.closed.by, "name": outcome.closed.name, "rule": outcome.closed.rule}
            if outcome.closed is not None
            else None
        ),
        "open": {"reason": outcome.open} if outcome.open is not None else None,
        "raised": {"type": outcome.raised} if outcome.raised is not None else None,
    }


def def_json(record: DefRecord) -> dict[str, Any]:
    return {
        "key": keys.to_json(record.key),
        "kind": record.kind,
        "span": keys.to_json(record.span),
        "accessor": record.accessor,
        "binding": record.binding,
        "is_async": record.is_async,
        "name": record.name,
        "parent": keys.to_json(record.parent),
        "cls": keys.to_json(record.cls) if record.cls is not None else None,
    }


def defs_in_order(index: DefIndex) -> list[DefRecord]:
    """The definitions in the dump's order: by module path, then where they start."""
    return sorted(
        index.records.values(),
        key=lambda one: (one.span.module.path, one.span.line, one.span.col, one.span.end_line, one.span.end_col),
    )
